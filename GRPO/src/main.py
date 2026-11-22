"""程序入口：加载 -> 训练前评估 -> GRPO 训练循环 -> 保存 -> 训练后评估。

    python main.py --debug                           # 本地用 tiny 模型验证流程能跑通
    python main.py --debug --model-name Qwen/Qwen2.5-0.5B-Instruct
    python main.py                                   # 服务器上按 config.py 默认配置完整训练
"""

import argparse
import json
import random
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import torch

from config import GRPOConfig, debug_config
from dataset import load_dataset
from evaluate import compare_samples, evaluate, save_samples
from model import get_trainable_parameters, load_model
from trainer import train_step


def parse_args() -> GRPOConfig:
    parser = argparse.ArgumentParser(description="Minimal single-GPU GRPO on GSM8K")
    parser.add_argument(
        "--debug", action="store_true", help="使用 config.debug_config() 在本地小规模验证"
    )
    parser.add_argument("--model-name", help="HF 模型名或本地模型目录")
    parser.add_argument("--dataset-name", help="本地 parquet 目录或 HF 数据集名（openai/gsm8k）")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--group-size", type=int)
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--eval-max-new-tokens", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--beta", type=float)
    parser.add_argument("--eval-size", type=int)
    parser.add_argument("--output-dir")
    parser.add_argument("--use-swanlab", action="store_true", default=None)
    args = vars(parser.parse_args())

    config = debug_config() if args.pop("debug") else GRPOConfig()
    for key, value in args.items():
        if value is not None:
            setattr(config, key, value)
    return config


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def init_logger(config: GRPOConfig):
    if not config.use_swanlab:
        return None
    import swanlab

    return swanlab.init(project=config.swanlab_project, config=asdict(config))


def main() -> None:
    # 1. 配置
    config = parse_args()
    set_seed(config.seed)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = init_logger(config)

    # 2. 模型与 Tokenizer（Base + LoRA）
    model, tokenizer = load_model(config)

    # 3. 数据集
    train_dataset, test_dataset = load_dataset(config)

    # 4. Optimizer：只优化 LoRA 参数
    optimizer = torch.optim.AdamW(get_trainable_parameters(model), lr=config.learning_rate)

    # 5. 训练前评估
    eval_before, samples_before = evaluate(
        model, tokenizer, test_dataset, config.eval_max_new_tokens
    )
    save_samples(samples_before, output_dir / "eval_before.jsonl")
    print(f"[Eval before] {eval_before}")

    # 6. 训练循环：每次只取一条 Prompt
    num_updates = 0
    log_path = output_dir / "train_log.jsonl"
    rollout_path = output_dir / "rollouts.jsonl"
    with log_path.open("w", encoding="utf-8") as log_file, \
            rollout_path.open("w", encoding="utf-8") as rollout_file:
        for step, example in enumerate(train_dataset):
            if step >= config.max_steps:
                break

            start = time.time()
            metrics, rollout = train_step(model, tokenizer, optimizer, example, config)
            metrics["step"] = step
            metrics["time"] = time.time() - start
            num_updates += not metrics["skipped"]
            metrics["num_updates"] = num_updates

            log_file.write(json.dumps(metrics) + "\n")
            log_file.flush()
            rollout_file.write(json.dumps({"step": step, **rollout}, ensure_ascii=False) + "\n")
            rollout_file.flush()
            if logger is not None:
                logger.log(
                    {k: v for k, v in metrics.items() if isinstance(v, (int, float))},
                    step=step,
                )

            if "loss" not in metrics:
                status = "skip (no signal)"
            else:
                status = (
                    f"loss={metrics['loss']:.4f} kl={metrics['kl']:.2e} "
                    f"grad_norm={metrics['grad_norm']:.3e} "
                    f"grad_nonzero={metrics['grad_nonzero_frac']:.2f} "
                    f"Δθ={metrics['param_update_norm']:.2e}"
                    + ("" if metrics["grad_finite"] else " NON-FINITE GRAD, step skipped")
                )
            print(
                f"step {step:4d} | r={metrics['rewards']} "
                f"μ={metrics['reward_mean']:.2f} σ={metrics['reward_std']:.2f} "
                f"A={metrics['advantages']} | len={metrics['response_length']:.0f} | "
                f"{status} | updates={num_updates} | {metrics['time']:.1f}s"
            )

    # 7. 保存 LoRA Adapter
    adapter_dir = output_dir / "lora_adapter"
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    print(f"Saved LoRA adapter to {adapter_dir}")

    # 8. 训练后评估（同一批测试题、同样的生成配置）
    eval_after, samples_after = evaluate(
        model, tokenizer, test_dataset, config.eval_max_new_tokens
    )
    save_samples(samples_after, output_dir / "eval_after.jsonl")
    print(f"[Eval after]  {eval_after}")

    comparison = compare_samples(samples_before, samples_after)
    save_samples(comparison, output_dir / "eval_compare.jsonl")
    status_counts = Counter(row["status"] for row in comparison)

    summary = {
        "eval_before": eval_before,
        "eval_after": eval_after,
        "delta_accuracy": eval_after["accuracy"] - eval_before["accuracy"],
        "status_counts": dict(status_counts),
        "num_steps": min(config.max_steps, len(train_dataset)),
        "num_updates": num_updates,
        "config": asdict(config),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(
        f"Accuracy: {eval_before['accuracy']:.3f} -> {eval_after['accuracy']:.3f} "
        f"(Δ={summary['delta_accuracy']:+.3f}), effective updates: {num_updates}"
    )
    print(
        f"Per-question: fixed={status_counts['fixed']} broken={status_counts['broken']} "
        f"both_correct={status_counts['both_correct']} both_wrong={status_counts['both_wrong']}"
    )
    if logger is not None:
        logger.finish()


if __name__ == "__main__":
    main()
