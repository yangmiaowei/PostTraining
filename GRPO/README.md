这个 demo 的任务是 GSM8K 数学题。流程是：

1. 从 GSM8K train split 取一批题。
2. 把每道题渲染成 chat prompt。
3. 用当前 LoRA 权重保存出一个 sampler。
4. 对同一道题采样 `group_size` 个回答。
5. 从回答里抽取最后一个 `\boxed{...}`。
6. 和 GSM8K 标准答案比较，答对 reward = 1，答错 reward = 0。
7. 在同一题的 group 内计算 advantage。
8. 构造 PyTRIO 的 `Datum`。
9. 用 `importance_sampling` / `ppo` / `cispo` 之一更新模型。
10. 记录 SwanLab，最后保存 LoRA 权重。

可以先跑一个成本比较低的版本：

```bash
trio login

uv run python experiments/grpo/01-demo-sync.py \
  --steps 10 \
  --batch-size 4 \
  --group-size 8 \
  --max-tokens 512 \
  --loss-fn importance_sampling \
  --swanlab-mode online
```

如果只是检查脚本是否能走通，可以先关掉 SwanLab：

```bash
uv run python experiments/grpo/01-demo-sync.py \
  --steps 1 \
  --batch-size 2 \
  --group-size 2 \
  --max-tokens 64 \
  --loss-fn importance_sampling \
  --swanlab-mode disabled
```
