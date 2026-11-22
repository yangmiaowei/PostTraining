"""GRPO Loss = -E[min(r·A, clip(r, 1-ε, 1+ε)·A)] + β·KL(π_θ || π_ref)。"""

import torch


def masked_mean(x: torch.Tensor, mask: torch.Tensor, dim: int | None = None) -> torch.Tensor:
    mask = mask.to(x.dtype)
    if dim is None:
        return (x * mask).sum() / mask.sum().clamp(min=1)
    return (x * mask).sum(dim=dim) / mask.sum(dim=dim).clamp(min=1)


def compute_grpo_loss(
    current_log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    ref_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    completion_mask: torch.Tensor,
    epsilon: float = 0.2,
    beta: float = 0.01,
) -> tuple[torch.Tensor, dict[str, float]]:
    """所有 log prob 形状为 [G, L]，advantages 为 [G]，completion_mask 为 [G, L]。"""
    advantages = advantages.to(current_log_probs.device).unsqueeze(1)

    # 1. Importance Ratio：r_t = exp(log π_θ - log π_old)
    ratio = torch.exp(current_log_probs - old_log_probs.detach())

    # 2. Clipped Surrogate Objective
    surrogate = ratio * advantages
    clipped_surrogate = torch.clamp(ratio, 1 - epsilon, 1 + epsilon) * advantages
    policy_objective = torch.min(surrogate, clipped_surrogate)

    # 3. KL Penalty（k3 估计，恒非负）：exp(Δ) - Δ - 1，Δ = log π_ref - log π_θ
    log_ref_ratio = ref_log_probs.detach() - current_log_probs
    kl = torch.exp(log_ref_ratio) - log_ref_ratio - 1

    # 最大化 objective 等价于最小化其相反数
    per_token_loss = -(policy_objective - beta * kl)

    # 先在每个 Completion 内对有效 token 取平均，再对 Group 取平均
    loss = masked_mean(per_token_loss, completion_mask, dim=1).mean()

    with torch.no_grad():
        is_clipped = ((ratio < 1 - epsilon) | (ratio > 1 + epsilon)).float()
        metrics = {
            "kl": masked_mean(kl, completion_mask).item(),
            "ratio_mean": masked_mean(ratio, completion_mask).item(),
            "clip_frac": masked_mean(is_clipped, completion_mask).item(),
        }
    return loss, metrics
