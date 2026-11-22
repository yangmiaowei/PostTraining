# GRPO

从零实现 GRPO（Group Relative Policy Optimization），并在 GSM8K 数学题上用单卡训练 Qwen2.5-1.5B-Instruct。

## 目录

| 目录 / 文件 | 内容 |
| --- | --- |
| `src/` | **最小 GRPO 实现**（PyTorch + Transformers + PEFT，单条 Prompt、单 GPU、无通信） |
| `data/gsm8k/` | GSM8K 的 train / test parquet（来自 `openai/gsm8k`，MIT 许可），训练时默认读取 |
| `results/` | 服务器上两轮完整训练的输出（日志、逐题评估、LoRA 权重），分析见设计文档第 9 章 |
| `docs/minimal_grpo_design.md` | `src/` 的设计与使用文档：算法流程、代码结构、实现细节、日志字段、训练诊断、资源估算 |
| `algorithm/` | GRPO 论文与原理资料 |
| `references/` | 参考实现：`tiny-grpo`、`grpo_reproduce`、`grpo`（PyTRIO 脚本） |

## 快速开始

```bash
cd src
pip install -r requirements.txt

python sanity_check.py      # 本地：正确性检查
python main.py --debug      # 本地：用 tiny 模型跑通完整流程
python main.py              # 服务器：正式训练，结果在 outputs/
```

详细说明见 [`src/README.md`](src/README.md) 与 [`docs/minimal_grpo_design.md`](docs/minimal_grpo_design.md)。
