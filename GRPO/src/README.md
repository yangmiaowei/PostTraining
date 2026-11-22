# GRPO 最小实现（单条 Prompt、单 GPU、无通信）

基于 PyTorch + Transformers + PEFT 从零实现的 GSM8K GRPO。
完整的设计、实现细节、日志字段说明和训练诊断见 [`../docs/minimal_grpo_design.md`](../docs/minimal_grpo_design.md)。

## 快速开始

所有命令都在本目录下执行。

```bash
pip install -r requirements.txt
```

**本地（Mac / CPU）：只验证代码能跑通**

```bash
python sanity_check.py      # 单元测试 + tiny 模型上的 7 项断言
python main.py --debug      # 完整闭环（评估 → 3 步训练 → 保存 → 评估），输出到 outputs_debug/
```

**服务器（GPU）：真实训练**

```bash
python sanity_check.py --model-name Qwen/Qwen2.5-1.5B-Instruct --max-new-tokens 128
python main.py --max-steps 10 --eval-size 10 --output-dir outputs_smoke   # 试跑
nohup python main.py > train.log 2>&1 &                                   # 正式训练
```

**使用训练后的模型**

```bash
python inference.py --question "Janet has 3 apples and buys 5 more. How many apples?"
python inference.py --eval-size 500
python inference.py --merge-to outputs/merged_model
```

## 文件

| 文件 | 职责 |
| --- | --- |
| `config.py` | 超参数与本地调试配置 |
| `dataset.py` | GSM8K → prompt + ground_truth |
| `model.py` | Base + LoRA；Reference = 关闭 Adapter |
| `rollout.py` | 一条 Prompt 采样 G 个回答 |
| `reward.py` | `\boxed{}` 抽取 + 数值比较 |
| `logprob.py` | 逐 token log prob |
| `advantage.py` | 组内标准化 Advantage |
| `grpo_loss.py` | Ratio → Clip → KL → Loss |
| `trainer.py` | 一次训练步的流程编排 |
| `evaluate.py` | Greedy 评估与前后对比 |
| `main.py` | 训练入口 |
| `inference.py` | 加载 Adapter 推理 / 评估 / 合并 |
| `sanity_check.py` | 正确性检查 |

## 输出（`outputs/`）

| 文件 | 内容 |
| --- | --- |
| `train_log.jsonl` | 每步：rewards、均值、标准差、advantages、loss、kl、梯度、参数变化量 |
| `rollouts.jsonl` | 每步：同一 Prompt 的 G 个完整回答及各自的 reward / advantage |
| `eval_before.jsonl` / `eval_after.jsonl` | 训练前 / 后逐题的回答与对错 |
| `eval_compare.jsonl` | 逐题对比：fixed / broken / both_correct / both_wrong |
| `summary.json` | 准确率变化、有效更新次数、完整配置 |
| `lora_adapter/` | 训练后的 LoRA 权重 |

各字段含义与正常取值见设计文档第 6、7 章。
