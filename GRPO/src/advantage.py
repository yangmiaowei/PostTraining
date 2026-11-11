


组内优势计算

这是 GRPO 区别于普通 PPO 的重要部分。






import torch

def compute_group_advantages(rewards):
    rewards = torch.tensor(
        rewards,
        dtype=torch.float32,
    )

    advantages = (
        rewards - rewards.mean()
    ) / (rewards.std(unbiased=False) + 1e-4)

    return advantages

def compute_group_advantages(rewards):
    rewards = torch.tensor(rewards)

    mean = rewards.mean()
    std = rewards.std(unbiased=False)

    advantages = (rewards - mean) / (std + 1e-8)

    return advantages