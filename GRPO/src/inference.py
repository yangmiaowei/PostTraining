"""加载训练后的 LoRA Adapter，用于单题推理、测试集评估或导出合并后的完整模型。

    python inference.py --question "Janet has 3 apples and buys 5 more. How many apples?"
    python inference.py --eval-size 100                 # 结果写入 outputs/eval_adapter.jsonl
    python inference.py --merge-to outputs/merged_model # 合并成普通 HF 模型，可直接 vLLM / from_pretrained
"""

import argparse
from pathlib import Path

from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer

from config import GRPOConfig
from dataset import load_dataset
from evaluate import evaluate, generate_answer, save_samples
from model import get_dtype, get_device


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter-dir", default="outputs/lora_adapter")
    parser.add_argument("--question")
    parser.add_argument("--eval-size", type=int)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--merge-to")
    args = parser.parse_args()

    device = get_device()
    # Base Model 路径记录在 adapter_config.json 中，这里会自动加载 Base + Adapter
    model = AutoPeftModelForCausalLM.from_pretrained(
        args.adapter_dir, dtype=get_dtype(device)
    ).to(device)
    tokenizer = AutoTokenizer.from_pretrained(args.adapter_dir)
    model.eval()

    if args.question:
        completion, _ = generate_answer(model, tokenizer, args.question, args.max_new_tokens)
        print(completion)

    if args.eval_size:
        config = GRPOConfig(eval_size=args.eval_size)
        _, test_dataset = load_dataset(config)
        metrics, samples = evaluate(model, tokenizer, test_dataset, args.max_new_tokens)
        output_path = Path(args.adapter_dir).parent / "eval_adapter.jsonl"
        save_samples(samples, output_path)
        print(f"{metrics}\nPer-question results: {output_path}")

    if args.merge_to:
        merged = model.merge_and_unload()
        merged.save_pretrained(args.merge_to)
        tokenizer.save_pretrained(args.merge_to)
        print(f"Saved merged model to {args.merge_to}")


if __name__ == "__main__":
    main()
