"""程序入口：加载 -> 训练前评估 -> GRPO 训练循环 -> 保存 -> 训练后评估。

    python main.py --debug                           # 本地用 tiny 模型验证流程能跑通
    python main.py --debug --model-name Qwen/Qwen2.5-0.5B-Instruct
    python main.py                                   # 服务器上按 config.py 默认配置完整训练
"""

import argparse
import json
import random
import time
from dataclasses import asdict
from pathlib import Path

import torch

from config import GRPOConfig, debug_config
from dataset import load_dataset
from evaluate import evaluate
from model import get_trainable_parameters, load_model
from trainer import train_step


def parse_args() -> GRPOConfig:
    parser = argparse.ArgumentParser(description="Minimal single-GPU GRPO on GSM8K")
    parser.add_argument(
        "--debug", action="store_true", help="使用 config.debug_config() 在本地小规模验证"
    )
    parser.add_argument("--model-name")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--group-size", type=int)
    parser.add_argument("--max-new-tokens", type=int)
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
    eval_before = evaluate(model, tokenizer, test_dataset, config.eval_max_new_tokens)
    print(f"[Eval before] {eval_before}")

    # 6. 训练循环：每次只取一条 Prompt
    num_updates = 0
    log_path = output_dir / "train_log.jsonl"
    with log_path.open("w", encoding="utf-8") as log_file:
        for step, example in enumerate(train_dataset):
            if step >= config.max_steps:
                break

            start = time.time()
            metrics = train_step(model, tokenizer, optimizer, example, config)
            metrics["step"] = step
            metrics["time"] = time.time() - start
            num_updates += not metrics["skipped"]
            metrics["num_updates"] = num_updates

            log_file.write(json.dumps(metrics) + "\n")
            log_file.flush()
            if logger is not None:
                logger.log(
                    {k: v for k, v in metrics.items() if isinstance(v, (int, float))},
                    step=step,
                )

            status = "skip (no signal)" if metrics["skipped"] else (
                f"loss={metrics['loss']:.4f} kl={metrics['kl']:.5f} "
                f"clip={metrics['clip_frac']:.3f} grad_norm={metrics['grad_norm']:.3f}"
            )
            print(
                f"step {step:4d} | rewards={metrics['rewards']} | "
                f"len={metrics['response_length']:.0f} | {status} | "
                f"updates={num_updates} | {metrics['time']:.1f}s"
            )

    # 7. 保存 LoRA Adapter
    adapter_dir = output_dir / "lora_adapter"
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    print(f"Saved LoRA adapter to {adapter_dir}")

    # 8. 训练后评估（同一批测试题、同样的生成配置）
    eval_after = evaluate(model, tokenizer, test_dataset, config.eval_max_new_tokens)
    print(f"[Eval after]  {eval_after}")

    summary = {
        "eval_before": eval_before,
        "eval_after": eval_after,
        "delta_accuracy": eval_after["accuracy"] - eval_before["accuracy"],
        "num_steps": min(config.max_steps, len(train_dataset)),
        "num_updates": num_updates,
        "config": asdict(config),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(
        f"Accuracy: {eval_before['accuracy']:.3f} -> {eval_after['accuracy']:.3f} "
        f"(Δ={summary['delta_accuracy']:+.3f}), effective updates: {num_updates}"
    )
    if logger is not None:
        logger.finish()


if __name__ == "__main__":
    main()
