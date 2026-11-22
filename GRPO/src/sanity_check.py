"""实现前后的正确性检查。

    python sanity_check.py --unit-only                           # 只跑纯张量测试，不加载模型
    python sanity_check.py                                       # 本地：tiny 模型
    python sanity_check.py --model-name Qwen/Qwen2.5-1.5B-Instruct --max-new-tokens 128  # 服务器

模型检查对应设计方案中的 6 条断言：
1. Old 与初始 Current log prob 一致
2. 初始 Policy 与 Reference log prob 一致（LoRA B 初始化为 0）
3. 初始 Importance Ratio ≈ 1
4. 初始 KL ≈ 0
5. Backward 后 LoRA 参数有非零梯度
6. Optimizer Step 后 LoRA 参数发生变化
"""

import argparse

import torch

from advantage import compute_advantages, has_learning_signal
from config import DEBUG_MODEL_NAME, GRPOConfig, debug_config
from grpo_loss import compute_grpo_loss
from reward import compute_reward
from rollout import build_completion_mask


def run_unit_checks() -> None:
    adv = compute_advantages([1.0, 0.0, 1.0, 0.0])
    assert torch.allclose(adv, torch.tensor([1.0, -1.0, 1.0, -1.0]), atol=1e-3), adv
    assert not has_learning_signal([1.0, 1.0, 1.0, 1.0])
    assert has_learning_signal([0.0, 1.0, 0.0, 0.0])

    assert compute_reward("so the answer is \\boxed{1,000}.", "1000") == 1.0
    assert compute_reward("\\boxed{48} wait no \\boxed{49}", "48") == 0.0
    assert compute_reward("The answer is 48", "48") == 0.0
    assert compute_reward("\\boxed{\\$18}", "18") == 1.0

    eos = [9]
    mask = build_completion_mask(torch.tensor([[1, 2, 9, 9, 9], [1, 2, 3, 4, 5]]), eos)
    assert mask.tolist() == [[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]], mask

    # ratio = 1、current = ref 时：loss = -mean(A) = 0，KL = 0；padding 不应影响 loss
    log_probs = torch.randn(4, 6, requires_grad=True)
    completion_mask = torch.tensor([[1] * 6, [1] * 3 + [0] * 3, [1] * 6, [1] * 2 + [0] * 4])
    loss, metrics = compute_grpo_loss(
        log_probs, log_probs.detach(), log_probs.detach(), adv, completion_mask
    )
    assert abs(loss.item()) < 1e-6 and abs(metrics["kl"]) < 1e-6, (loss, metrics)
    loss.backward()
    assert log_probs.grad[completion_mask == 0].abs().sum() == 0
    assert log_probs.grad[completion_mask == 1].abs().sum() > 0

    # ratio 超出 1+ε 且 A>0 时被截断，梯度为 0
    old = torch.zeros(1, 1)
    current = torch.full((1, 1), 0.5, requires_grad=True)
    loss, metrics = compute_grpo_loss(
        current, old, current.detach(), torch.tensor([1.0]), torch.ones(1, 1), epsilon=0.2, beta=0.0
    )
    loss.backward()
    assert current.grad.abs().item() == 0 and metrics["clip_frac"] == 1.0
    print("[OK] unit checks passed")


def run_model_checks(config: GRPOConfig) -> None:
    from dataset import load_dataset
    from logprob import compute_log_probs
    from model import get_reference_log_probs, get_trainable_parameters, load_model
    from rollout import generate_group

    model, tokenizer = load_model(config)
    train_dataset, _ = load_dataset(config)
    example = train_dataset[0]

    group = generate_group(
        model, tokenizer, example["prompt"], config.group_size, config.max_new_tokens
    )
    print(f"completion lengths: {group.completion_lengths}")
    print(f"completion[0]: {group.completions[0][:300]!r}")
    inputs = (group.sequence_ids, group.attention_mask, group.prompt_len)
    mask = group.completion_mask.bool()

    model.eval()
    old = compute_log_probs(model, *inputs, requires_grad=False)
    ref = get_reference_log_probs(model, *inputs)
    model.train()
    current = compute_log_probs(model, *inputs, requires_grad=True)

    old_diff = (current.detach() - old)[mask].abs().max().item()
    ref_diff = (old - ref)[mask].abs().max().item()
    print(f"1. max|current - old| = {old_diff:.2e}")
    print(f"2. max|policy - ref|  = {ref_diff:.2e}")
    assert old_diff < 1e-2 and ref_diff < 1e-2

    # 用人为构造的非零 advantage，保证一定有梯度
    advantages = torch.tensor([1.0, -1.0] * (config.group_size // 2) + [0.0] * (config.group_size % 2))
    loss, metrics = compute_grpo_loss(current, old, ref, advantages, group.completion_mask)
    print(f"3. ratio_mean = {metrics['ratio_mean']:.6f}")
    print(f"4. kl = {metrics['kl']:.2e}")
    assert abs(metrics["ratio_mean"] - 1) < 1e-2 and metrics["kl"] < 1e-3

    params = get_trainable_parameters(model)
    optimizer = torch.optim.AdamW(params, lr=1e-3)
    optimizer.zero_grad()
    loss.backward()
    grad_norm = sum(p.grad.norm().item() ** 2 for p in params if p.grad is not None) ** 0.5
    print(f"5. LoRA grad norm = {grad_norm:.4e}")
    assert grad_norm > 0

    before = [p.detach().clone() for p in params]
    optimizer.step()
    changed = sum(not torch.equal(b, p) for b, p in zip(before, params))
    print(f"6. LoRA tensors changed: {changed}/{len(params)}")
    assert changed > 0

    model.eval()
    new_ref = get_reference_log_probs(model, *inputs)
    assert torch.allclose(new_ref, ref, atol=1e-2), "Reference policy must stay fixed"
    print("[OK] model checks passed (reference policy unchanged after update)")

    run_train_step_check(model, tokenizer, train_dataset, config)


def run_train_step_check(model, tokenizer, train_dataset, config: GRPOConfig) -> None:
    """跑一次完整的 train_step。小模型几乎答不对题，所以把 reward 替换成交替的 1/0，
    保证 Group 内有学习信号，从而走到 Backward + Optimizer Step。"""
    import trainer
    from model import get_trainable_parameters

    calls = iter(range(10**9))
    original_reward = trainer.compute_reward
    trainer.compute_reward = lambda completion, ground_truth: float(next(calls) % 2)
    try:
        optimizer = torch.optim.AdamW(get_trainable_parameters(model), lr=config.learning_rate)
        metrics, rollout = trainer.train_step(
            model, tokenizer, optimizer, train_dataset[1], config
        )
    finally:
        trainer.compute_reward = original_reward

    print(f"7. train_step metrics: {metrics}")
    assert not metrics["skipped"] and torch.isfinite(torch.tensor(metrics["loss"]))
    assert metrics["grad_finite"] and metrics["grad_nonzero_frac"] > 0
    assert metrics["param_update_norm"] > 0
    assert len(rollout["samples"]) == config.group_size
    print("[OK] full train_step passed")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--unit-only", action="store_true")
    parser.add_argument(
        "--model-name",
        default=DEBUG_MODEL_NAME,
        help="默认用 tiny 模型做本地验证；服务器上可换成 Qwen/Qwen2.5-1.5B-Instruct",
    )
    parser.add_argument("--max-new-tokens", type=int, default=32)
    args = parser.parse_args()

    run_unit_checks()
    if not args.unit_only:
        config = debug_config()
        config.model_name = args.model_name
        config.max_new_tokens = args.max_new_tokens
        run_model_checks(config)


if __name__ == "__main__":
    main()
