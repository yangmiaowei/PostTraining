"""在固定的 GSM8K 测试子集上用 greedy decoding 计算准确率，训练前后各跑一次。"""

import json
from pathlib import Path

import datasets
import torch
from tqdm import tqdm
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from reward import compute_reward, extract_boxed
from rollout import build_prompt_ids


@torch.no_grad()
def generate_answer(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompt: str,
    max_new_tokens: int = 512,
) -> tuple[str, int]:
    """Greedy 生成一个回答，返回 (completion 文本, 生成 token 数)。"""
    device = next(model.parameters()).device
    prompt_ids = build_prompt_ids(tokenizer, prompt).to(device)
    output_ids = model.generate(
        input_ids=prompt_ids,
        attention_mask=torch.ones_like(prompt_ids),
        do_sample=False,
        temperature=None,
        top_p=None,
        top_k=None,
        max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.pad_token_id,
    )
    completion_ids = output_ids[0, prompt_ids.shape[1]:]
    return tokenizer.decode(completion_ids, skip_special_tokens=True), len(completion_ids)


def evaluate(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    test_dataset: datasets.Dataset,
    max_new_tokens: int = 512,
) -> tuple[dict, list[dict]]:
    """返回 (汇总指标, 逐题结果)。"""
    model.eval()
    samples = []

    for index, example in enumerate(tqdm(test_dataset, desc="Evaluating", unit="question")):
        completion, length = generate_answer(model, tokenizer, example["prompt"], max_new_tokens)
        samples.append({
            "index": index,
            "question": example["prompt"],
            "ground_truth": example["ground_truth"],
            "predicted": extract_boxed(completion),
            "correct": compute_reward(completion, example["ground_truth"]) == 1.0,
            "response_length": length,
            "completion": completion,
        })

    metrics = {
        "accuracy": sum(s["correct"] for s in samples) / len(samples),
        "mean_response_length": sum(s["response_length"] for s in samples) / len(samples),
        "num_questions": len(samples),
    }
    return metrics, samples


def save_samples(samples: list[dict], path: Path) -> None:
    with path.open("w", encoding="utf-8") as f:
        for sample in samples:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")


def compare_samples(before: list[dict], after: list[dict]) -> list[dict]:
    """逐题对比训练前后的结果，status 为 fixed / broken / both_correct / both_wrong。"""
    status_names = {
        (False, True): "fixed",
        (True, False): "broken",
        (True, True): "both_correct",
        (False, False): "both_wrong",
    }
    return [
        {
            "index": b["index"],
            "status": status_names[(b["correct"], a["correct"])],
            "question": b["question"],
            "ground_truth": b["ground_truth"],
            "predicted_before": b["predicted"],
            "predicted_after": a["predicted"],
            "completion_before": b["completion"],
            "completion_after": a["completion"],
        }
        for b, a in zip(before, after)
    ]
