def train_one_group(episodes):

    optimizer.zero_grad()

    for episode in episodes:

        new_log_probs = model.get_log_probs(
            episode.prompt_ids,
            episode.response_ids
        )

        loss = grpo_loss(
            new_log_probs,
            episode.old_log_probs,
            episode.ref_log_probs,
            episode.advantage
        )

        (loss / len(episodes)).backward()

    optimizer.step()

先完成整个 Group 的生成、Reward 和 Advantage 计算。

然后逐条计算 Loss，累积梯度，最后只执行一次 optimizer.step()。

这样在一次 Group 更新过程中，所有 Response 使用的都是同一份更新前的策略参数，避免逐条更新导致 Old Policy 与 New Policy 的对应关系混乱。
"""一次 GRPO Training Step 的流程编排。

这里只负责组织顺序，Reward / Advantage / Log Prob / Loss 的具体实现都在各自模块中。
"""

import torch
from peft import PeftModel
from transformers import PreTrainedTokenizerBase

from advantage import compute_advantages, has_learning_signal
from config import GRPOConfig
from grpo_loss import compute_grpo_loss
from logprob import compute_log_probs
from model import get_reference_log_probs, get_trainable_parameters
from reward import compute_reward
from rollout import generate_group


def train_step(
    model: PeftModel,
    tokenizer: PreTrainedTokenizerBase,
    optimizer: torch.optim.Optimizer,
    example: dict,
    config: GRPOConfig,
) -> dict:
    # 1. Prompt 与 Ground Truth
    prompt, ground_truth = example["prompt"], example["ground_truth"]

    # 2. Rollout：同一 Prompt 采样 G 个 Completion
    group = generate_group(
        model,
        tokenizer,
        prompt,
        group_size=config.group_size,
        max_new_tokens=config.max_new_tokens,
        temperature=config.temperature,
        top_p=config.top_p,
    )

    # 3. Reward
    rewards = [compute_reward(c, ground_truth) for c in group.completions]
    metrics = {
        "reward_mean": sum(rewards) / len(rewards),
        "rewards": rewards,
        "response_length": sum(group.completion_lengths) / len(rewards),
        "skipped": False,
    }

    # 4. Advantage；Group 内 reward 全相同则没有学习信号，跳过本次更新
    if not has_learning_signal(rewards):
        metrics["skipped"] = True
        return metrics
    advantages = compute_advantages(rewards, eps=config.adv_eps)

    # 5. Old / Reference Log Prob：必须在本次参数更新之前计算
    inputs = (group.sequence_ids, group.attention_mask, group.prompt_len)
    model.eval()
    old_log_probs = compute_log_probs(model, *inputs, requires_grad=False)
    ref_log_probs = get_reference_log_probs(model, *inputs)

    # 6. Current Log Prob：保留计算图
    model.train()
    current_log_probs = compute_log_probs(model, *inputs, requires_grad=True)

    # 7. GRPO Loss
    loss, loss_metrics = compute_grpo_loss(
        current_log_probs,
        old_log_probs,
        ref_log_probs,
        advantages,
        group.completion_mask,
        epsilon=config.epsilon,
        beta=config.beta,
    )

    # 8. Backward + 9. Optimizer Step（只更新 LoRA Adapter）
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(
        get_trainable_parameters(model), max_norm=config.max_grad_norm
    )
    optimizer.step()
    model.eval()

    metrics.update(loss_metrics)
    metrics["loss"] = loss.item()
    metrics["grad_norm"] = grad_norm.item()
    return metrics
