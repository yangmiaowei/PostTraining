# GRPO 最小实现 Demo（单条 Prompt、单 GPU、无通信）

基于 PyTorch + Transformers + PEFT 从零实现的 GSM8K GRPO，设计见 `../docs/fangan2.md`。

## 流程

```
dataset.py   GSM8K -> {prompt, ground_truth}
   │
trainer.py   一次 train_step（只做编排）
   ├── rollout.py     Prompt -> G 个 Completion（model.generate）
   ├── reward.py      Completion -> 0/1 Reward（\boxed{} + 数值/Math-Verify 比较）
   ├── advantage.py   Rewards -> (r - mean) / (std + eps)，全相同则跳过
   ├── logprob.py     Old（no_grad）/ Current（带梯度）log prob
   ├── model.py       Reference log prob = 关闭 LoRA Adapter 的 Base Model
   ├── grpo_loss.py   Ratio -> Clip -> KL(k3) -> Loss
   └── Backward + clip_grad_norm + AdamW（只更新 LoRA）
   │
evaluate.py  训练前后在固定 100 道测试题上 greedy 评估 Accuracy
main.py      入口
```

## 运行

```bash
pip install -r requirements.txt

# ---------- 本地（Mac / CPU）：只验证代码能跑通 ----------
# 纯张量测试 + 设计方案中的 6 条模型断言 + 一次完整 train_step
python sanity_check.py
# 完整闭环（评估 -> 3 步训练 -> 保存 -> 评估），输出到 outputs_debug/
python main.py --debug

# ---------- 服务器（GPU）：真实训练 ----------
python sanity_check.py --model-name Qwen/Qwen2.5-1.5B-Instruct --max-new-tokens 128
python main.py        # Qwen2.5-1.5B-Instruct，300 step，G=4
```

`--debug` 使用 `config.debug_config()`：模型为随机初始化的 `trl-internal-testing/tiny-Qwen2ForCausalLM-2.5`
（约 2.4M 参数，与 Qwen2.5 共用 tokenizer / chat template），只验证代码路径，不代表训练效果。
它答不对题，所以 `main.py --debug` 中每步都会因"无学习信号"跳过更新；
更新路径由 `sanity_check.py` 第 7 项（人为构造 reward）覆盖。
需要一个真实但较小的模型时可以加 `--model-name Qwen/Qwen2.5-0.5B-Instruct`。

输出位于 `outputs/`：

- `train_log.jsonl`：每步的 rewards、loss、kl、clip_frac、grad_norm、是否跳过、有效更新次数
- `summary.json`：训练前后 Accuracy、ΔAccuracy、有效更新次数
- `lora_adapter/`：训练后的 LoRA 权重

## 实现要点

- 一条 Prompt 只生成一个 Group（`num_return_sequences` 等价写法：prompt 复制 G 份），不存在多 Prompt Batch。
- 采样时显式设置 `top_k=0, repetition_penalty=1.0`，保证采样分布就是 π_old 本身，importance ratio 才成立。
- Old log prob 在更新前用同一模型重新前向得到；每组只做一次更新，所以 ratio 数值上恒为 1，但梯度形式与完整 GRPO 一致。
- `lora_dropout=0`：dropout 会让同一参数的两次前向结果不同，使 ratio 偏离 1。
- Loss 先在每个 Completion 内对有效 token 求平均，再对 Group 求平均；Prompt 和 EOS 之后的 padding 不参与。
