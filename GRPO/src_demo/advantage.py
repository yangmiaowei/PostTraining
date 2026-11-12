"""组内 Advantage：A_i = (r_i - mean(r)) / (std(r) + eps)。"""

import torch


def compute_advantages(rewards: list[float], eps: float = 1e-4) -> torch.Tensor:
    """返回 [G]，每个 Completion 一个标量，后续广播到它的所有 token 上。

    std 使用总体标准差：rewards = [1, 0, 1, 0] -> std = 0.5 -> advantages ≈ [1, -1, 1, -1]。
    """
    r = torch.tensor(rewards, dtype=torch.float32)
    return (r - r.mean()) / (r.std(unbiased=False) + eps)


def has_learning_signal(rewards: list[float]) -> bool:
    """Group 内 reward 全部相同时 advantage 全为 0，这次更新没有意义，应当跳过。"""
    return max(rewards) > min(rewards)
