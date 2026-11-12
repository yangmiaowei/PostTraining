"""在固定的 GSM8K 测试子集上用 greedy decoding 计算准确率，训练前后各跑一次。"""

import datasets
import torch
from tqdm import tqdm
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from reward import compute_reward
from rollout import build_prompt_ids


@torch.no_grad()
def evaluate(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    test_dataset: datasets.Dataset,
    max_new_tokens: int = 256,
) -> dict:
    model.eval()
    device = next(model.parameters()).device
    rewards, lengths = [], []

    for example in tqdm(test_dataset, desc="Evaluating", unit="question"):
        prompt_ids = build_prompt_ids(tokenizer, example["prompt"]).to(device)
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
        completion = tokenizer.decode(completion_ids, skip_special_tokens=True)

        rewards.append(compute_reward(completion, example["ground_truth"]))
        lengths.append(len(completion_ids))

    return {
        "accuracy": sum(rewards) / len(rewards),
        "mean_response_length": sum(lengths) / len(lengths),
        "num_questions": len(rewards),
    }
