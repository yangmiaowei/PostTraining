"""Rollout：用当前 Policy 对同一条 Prompt 采样 G 个 Completion。"""

from dataclasses import dataclass

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

SYSTEM_PROMPT = "Please reason step by step, and put your final answer within \\boxed{}."


@dataclass
class RolloutGroup:
    """一条 Prompt 的 G 个回答。

    sequence_ids    : [G, P + L]  prompt + completion，completion 结束后用 pad 填充
    attention_mask  : [G, P + L]
    completion_mask : [G, L]      completion 中的有效 token（含第一个 EOS）为 1
    """

    prompt_len: int
    sequence_ids: torch.Tensor
    attention_mask: torch.Tensor
    completion_mask: torch.Tensor
    completions: list[str]

    @property
    def completion_lengths(self) -> list[int]:
        return self.completion_mask.sum(dim=1).tolist()


def build_prompt_ids(tokenizer: PreTrainedTokenizerBase, prompt: str) -> torch.Tensor:
    """把题目渲染成 chat 格式，返回 [1, P] 的 token ids。"""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    return tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids


def _get_eos_token_ids(model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase) -> list[int]:
    eos = model.generation_config.eos_token_id
    if eos is None:
        eos = tokenizer.eos_token_id
    return eos if isinstance(eos, list) else [eos]


def build_completion_mask(completion_ids: torch.Tensor, eos_token_ids: list[int]) -> torch.Tensor:
    """保留到第一个 EOS（含），其后的 padding 全部置 0。"""
    eos = torch.tensor(eos_token_ids, device=completion_ids.device)
    is_eos = torch.isin(completion_ids, eos).long()
    eos_seen_before = torch.cumsum(is_eos, dim=1) - is_eos
    return (eos_seen_before == 0).long()


@torch.no_grad()
def generate_group(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompt: str,
    group_size: int,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_p: float = 1.0,
) -> RolloutGroup:
    model.eval()
    device = next(model.parameters()).device

    prompt_ids = build_prompt_ids(tokenizer, prompt).to(device)
    prompt_len = prompt_ids.shape[1]
    input_ids = prompt_ids.repeat(group_size, 1)

    eos_token_ids = _get_eos_token_ids(model, tokenizer)
    # 采样分布必须就是 π_old 本身，否则 importance ratio 不成立。
    # 因此显式覆盖 Qwen generation_config 里默认的 top_k / repetition_penalty。
    sequence_ids = model.generate(
        input_ids=input_ids,
        attention_mask=torch.ones_like(input_ids),
        do_sample=True,
        temperature=temperature,
        top_p=top_p,
        top_k=0,
        repetition_penalty=1.0,
        max_new_tokens=max_new_tokens,
        eos_token_id=eos_token_ids,
        pad_token_id=tokenizer.pad_token_id,
        use_cache=True,
    )

    completion_ids = sequence_ids[:, prompt_len:]
    completion_mask = build_completion_mask(completion_ids, eos_token_ids)
    sequence_ids[:, prompt_len:] = completion_ids.masked_fill(
        completion_mask == 0, tokenizer.pad_token_id
    )
    attention_mask = torch.cat(
        [torch.ones_like(input_ids), completion_mask], dim=1
    )

    completions = [
        tokenizer.decode(ids[mask.bool()], skip_special_tokens=True)
        for ids, mask in zip(completion_ids, completion_mask)
    ]
    return RolloutGroup(
        prompt_len=prompt_len,
        sequence_ids=sequence_ids,
        attention_mask=attention_mask,
        completion_mask=completion_mask,
        completions=completions,
    )
