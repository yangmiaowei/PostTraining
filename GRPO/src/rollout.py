职责：
1. 接收一道 Prompt。
2. 采样 G 个 Response。
3. 保存每个 Response 的 Token IDs。
4. 计算 Old Log Probability。
5. 计算 Reference Log Probability。
6. 返回 Rollout 数据。





建议定义一个数据结构：
@dataclass
class Episode:
    prompt_ids: list[int]
    response_ids: list[int]

    old_log_probs: torch.Tensor
    ref_log_probs: torch.Tensor

    reward: float = 0.0
    advantage: float = 0.0




核心函数：
def generate_group(
    model,
    prompt,
    group_size
) -> list[Episode]:
    ...

输出：
episodes = [
    Episode(...),
    Episode(...),
    Episode(...),
    Episode(...)
]


第一版不需要维护独立的 Old Policy Model：
当前 Policy
    |
    | 生成 G 个回答
    |
    | 计算生成时的 Log Probability
    |
    v
保存 old_log_probs
    |
    | 后续更新当前 Policy
    |
    v
计算 new_log_probs
只要在参数更新前保存了旧 Log Probability，就可以计算策略比值。

为了让 Demo 的概率计算和采样策略保持一致，第一版建议先使用 temperature=1.0、不使用 Top-p 截断，避免引入采样分布与训练概率不一致的问题。


from dataclasses import dataclass
from typing import Any

import pytrio as trio

from reward import grade_answer


@dataclass
class RolloutSample:
    """一条采样结果，以及构造 importance_sampling 所需的旧策略 logprobs。"""

    tokens: list[int]
    logprobs: list[float]
    text: str
    reward: float
    advantage: float

def run_rollout_group(
    sampler,
    prompt,
    ground_truth,
    sampling_params,
    group_size,
):
    outputs = sampler.generate(
        [prompt] * group_size,
        sampling_params,
    )

    samples = []

    for output in outputs[0].outputs:
        completion = output.text
        tokens = output.token_ids

        reward = compute_reward(
            completion,
            ground_truth,
        )

        samples.append({
            "completion": completion,
            "tokens": tokens,
            "reward": reward,
        })

    return samples

def run_rollout_group(
    sampling_client: Any,
    tokenizer: Any,
    prompt_tokens: list[int],
    ground_truth: str,
    sampling_params: trio.SamplingParams,
    group_size: int,
) -> list[RolloutSample]:
    """同步采样一个 prompt 的 group_size 个 completion，并计算组内 advantage。"""
    # 对同一个 prompt 一次采样 group_size 个回答；同步 API 返回 future，所以这里立刻 `.result()` 等待。
    result = sampling_client.sample(
        prompt=trio.ModelInput.from_ints(prompt_tokens),
        num_samples=group_size,
        sampling_params=sampling_params,
        return_text=True,
    ).result()

    # 先把本组内每个回答的 token、旧策略 logprob、文本和 reward 收集起来。
    # advantage 需要等整组 reward 都算完后，减去组内均值才能得到。
    rewards: list[float] = []
    raw_samples: list[tuple[list[int], list[float], str]] = []

    for sequence in result.sequences:
        # return_text=True 时通常会直接返回文本；如果没有文本，就用 tokenizer 从 token 解码。
        text = sequence.text
        if text is None:
            text = tokenizer.decode(sequence.tokens, skip_special_tokens=True)

        # PyTRIO 采样返回 completion token 的 logprobs；
        # 后续 importance_sampling loss 需要用这组 logprobs 作为“采样时旧策略”的概率。
        tokens = list(sequence.tokens)
        logprobs = [float(value) for value in sequence.logprobs]
        if len(tokens) != len(logprobs):
            raise ValueError(
                f"Generated token/logprob length mismatch: {len(tokens)} != {len(logprobs)}"
            )

        # reward 只看模型回答里最后一个 \boxed{}，和 GSM8K 标准答案一致则为 1，否则为 0。
        reward = grade_answer(text, ground_truth)
        rewards.append(reward)
        raw_samples.append((tokens, logprobs, text))

    # GRPO 的核心是组内相对优势：同一道题里，比平均 reward 高的回答得到正 advantage。
    mean_reward = sum(rewards) / len(rewards)
    return [
        RolloutSample(
            tokens=tokens,
            logprobs=logprobs,
            text=text,
            reward=reward,
            advantage=reward - mean_reward,
        )
        for (tokens, logprobs, text), reward in zip(raw_samples, rewards, strict=True)
    ]
