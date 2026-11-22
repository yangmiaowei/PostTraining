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
from reward import compute_reward, extract_boxed
from rollout import generate_group


def _global_norm(tensors: list[torch.Tensor]) -> float:
    return torch.sqrt(sum((t.detach().float() ** 2).sum() for t in tensors)).item()


def _gradient_stats(params: list[torch.nn.Parameter]) -> dict:
    """LoRA 参数的梯度健康度。

    第一次更新时 lora_B 为 0，lora_A 的梯度也恒为 0，所以 grad_nonzero_frac 约为 0.5；
    之后 lora_B 被更新，该值应接近 1.0。若一直为 0，说明梯度没有传到 LoRA。
    """
    grads = [p.grad for p in params if p.grad is not None]
    return {
        "grad_nonzero_frac": sum(bool(g.abs().sum() > 0) for g in grads) / len(params),
        "grad_finite": all(bool(torch.isfinite(g).all()) for g in grads),
    }


def train_step(
    model: PeftModel,
    tokenizer: PreTrainedTokenizerBase,
    optimizer: torch.optim.Optimizer,
    example: dict,
    config: GRPOConfig,
) -> tuple[dict, dict]:
    """返回 (metrics, rollout)。metrics 是数值指标，rollout 是本组 G 个回答的完整记录。"""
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

    # 4. Advantage；Group 内 reward 全相同则没有学习信号，跳过本次更新
    skipped = not has_learning_signal(rewards)
    advantages = (
        torch.zeros(len(rewards)) if skipped
        else compute_advantages(rewards, eps=config.adv_eps)
    )

    rewards_tensor = torch.tensor(rewards)
    metrics = {
        "rewards": rewards,
        "reward_mean": rewards_tensor.mean().item(),
        "reward_std": rewards_tensor.std(unbiased=False).item(),
        "advantages": [round(a, 4) for a in advantages.tolist()],
        "completion_lengths": group.completion_lengths,
        "response_length": sum(group.completion_lengths) / len(rewards),
        "skipped": skipped,
    }
    rollout = {
        "prompt": prompt,
        "ground_truth": ground_truth,
        "reward_mean": metrics["reward_mean"],
        "reward_std": metrics["reward_std"],
        "skipped": skipped,
        "samples": [
            {
                "predicted": extract_boxed(completion),
                "reward": reward,
                "advantage": round(advantage, 4),
                "length": length,
                "completion": completion,
            }
            for completion, reward, advantage, length in zip(
                group.completions, rewards, advantages.tolist(), group.completion_lengths
            )
        ],
    }
    if skipped:
        return metrics, rollout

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

    # 8. Backward
    params = get_trainable_parameters(model)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    grad_stats = _gradient_stats(params)
    # 返回的是裁剪前的总梯度范数
    grad_norm = torch.nn.utils.clip_grad_norm_(params, max_norm=config.max_grad_norm)

    # 9. Optimizer Step（只更新 LoRA Adapter），梯度异常时放弃本次更新
    params_before = [p.detach().clone() for p in params]
    if grad_stats["grad_finite"]:
        optimizer.step()
    else:
        optimizer.zero_grad(set_to_none=True)
        metrics["skipped"] = True
    model.eval()

    metrics.update(loss_metrics)
    metrics.update(grad_stats)
    metrics["loss"] = loss.item()
    metrics["grad_norm"] = grad_norm.item()
    metrics["param_update_norm"] = _global_norm(
        [p - before for p, before in zip(params, params_before)]
    )
    metrics["lora_param_norm"] = _global_norm(params)
    return metrics, rollout
