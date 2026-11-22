# GRPO 最小实现：单条 Prompt、单 GPU、无通信

> 本文是 `GRPO/src/` 的设计与使用文档，与当前代码保持一致。
>
> - 第 1～3 章：做什么、算法怎么走、代码怎么分
> - 第 4 章：容易写错的实现细节
> - 第 5～6 章：怎么跑、跑完看什么文件
> - 第 7～8 章：怎么判断训练是否正常、资源与时间估算
> - 第 9 章：实验记录（服务器上两轮完整训练的结果与分析）
> - 第 10 章：边界与后续扩展

---

## 1. 定位与范围

**目标**：基于 PyTorch + Transformers + PEFT，从零实现一个能在 GSM8K 上真实训练的单机单卡 GRPO，亲手跑通 GRPO 的完整闭环：

```
Prompt → Rollout(G 个回答) → Reward → Advantage → Log Prob → GRPO Loss → Backward → Optimizer Step → Evaluation
```

它不是 TRL `GRPOTrainer` 的调用示例，也不是工业级 RL 框架。核心实现约 500 行。

### 1.1 四个设计决策

| 问题 | 选择 | 原因 |
| --- | --- | --- |
| 是否用 LoRA | 用 | 显存小；Reference Policy 可以直接用"关闭 Adapter 的 Base Model"，不必再加载一份模型 |
| 是否用多 Prompt Batch | 不用 | 每步只处理 1 条 Prompt，代码最直观 |
| 是否用分布式 / 通信 | 不用 | 单 GPU；没有 Ray、DeepSpeed、vLLM、PyTRIO、NCCL |
| 是否保留 KL 约束 | 保留 | 保持经典 GRPO 形式，用 β·KL(π_θ‖π_ref) 防止偏离初始模型太远 |

**不使用 Batch ≠ 只生成一个回答。** 每条 Prompt 仍然采样 G 个回答组成一个 Group，这是计算组内相对优势的前提：

```
Prompt: Janet's ducks lay 16 eggs per day ...      Ground Truth: 18

回答 1: ... \boxed{18}   Reward = 1
回答 2: ... \boxed{20}   Reward = 0
回答 3: ... \boxed{18}   Reward = 1
回答 4: ... (被截断)      Reward = 0
```

### 1.2 技术选型

| 组件 | 选择 |
| --- | --- |
| 框架 | PyTorch、Transformers、PEFT（LoRA） |
| 正式模型 | `Qwen/Qwen2.5-1.5B-Instruct` |
| 本地调试模型 | `trl-internal-testing/tiny-Qwen2ForCausalLM-2.5`（随机初始化，约 2.4M 参数） |
| 数据集 | GSM8K（`openai/gsm8k` 的 `main`），train 7473 条、test 1319 条；已随仓库放在 `GRPO/data/gsm8k/`，无需下载 |
| 奖励 | 规则奖励（RLVR）：`\boxed{}` 抽取 + 数值比较，Math-Verify 兜底 |
| 采样 | `model.generate()` |
| 日志 | JSONL 文件 + 终端；SwanLab 可选 |

---

## 2. 算法流程

### 2.1 一次训练步（`trainer.train_step`）

```
1. 取 Prompt 与 Ground Truth
2. Rollout     用当前 Policy 对同一 Prompt 采样 G 个 Completion                 (no_grad)
3. Reward      每个 Completion 判对错 → r_i ∈ {0, 1}
4. Advantage   A_i = (r_i - mean(r)) / (std(r) + eps)
               若组内 reward 全相同 → 无学习信号，记录日志后直接返回（跳过 5~9）
5. Old LogProb      更新前的 Policy 对 Completion 的逐 token log prob          (no_grad)
   Ref LogProb      关闭 LoRA Adapter 后的同一模型                             (no_grad)
6. Current LogProb  同一 Policy 重新前向，保留计算图                            (grad)
7. GRPO Loss
8. Backward，检查梯度，clip_grad_norm
9. AdamW Step（只更新 LoRA），记录参数变化量
```

**顺序约束**：Old 和 Ref log prob 必须在 `optimizer.step()` 之前计算，否则无法构造正确的 importance ratio。

### 2.2 公式

记 Completion $i$ 的第 $t$ 个 token 为 $y_{i,t}$，$\pi_\theta$ 为当前策略、$\pi_{old}$ 为采样时的策略、$\pi_{ref}$ 为初始策略。

**组内 Advantage**（每个 Completion 一个标量，广播到它的所有 token）：

$$A_i = \frac{r_i - \operatorname{mean}(r)}{\operatorname{std}(r) + \epsilon_{adv}}$$

`std` 用总体标准差：$r = [1,0,1,0]$ 时 $\mu = 0.5,\ \sigma = 0.5$，得到 $A \approx [1,-1,1,-1]$。

**Importance Ratio**：

$$\rho_{i,t} = \exp\big(\log\pi_\theta(y_{i,t}) - \log\pi_{old}(y_{i,t})\big)$$

**Clipped Surrogate**：

$$L^{clip}_{i,t} = \min\big(\rho_{i,t} A_i,\ \operatorname{clip}(\rho_{i,t}, 1-\epsilon, 1+\epsilon) A_i\big)$$

**KL 惩罚**（k3 估计，恒非负），$\Delta = \log\pi_{ref} - \log\pi_\theta$：

$$D_{KL} \approx e^{\Delta} - \Delta - 1$$

**最终 Loss**（先在每个 Completion 内对有效 token 求平均，再对 Group 求平均）：

$$\mathcal{L} = \frac{1}{G}\sum_{i=1}^{G} \frac{1}{|y_i|}\sum_{t} -\big(L^{clip}_{i,t} - \beta D_{KL,i,t}\big)$$

### 2.3 Log Probability 的含义

模型在每个位置输出整张词表的 logits，`log_softmax` 后取出实际生成的那个 token 对应的值，就是该 token 的 log prob。用对数是因为：概率连乘会下溢，取对数后变成加法；并且 ratio 可以写成 log prob 之差的指数。

三种 log prob 由同一个函数 `logprob.compute_log_probs` 计算，区别只在调用条件：

| | 何时计算 | Adapter | 梯度 |
| --- | --- | --- | --- |
| Old | 更新前 | 开启 | 无 |
| Reference | 更新前 | **关闭** | 无 |
| Current | 训练前向 | 开启 | **保留** |

三者形状都是 `[G, L]`，与 Completion token 一一对应，而不是一个标量。

---

## 3. 代码结构

### 3.1 目录

```
GRPO/src/
├── config.py         超参数（GRPOConfig）+ 本地调试配置（debug_config）
├── dataset.py        GSM8K → {"prompt", "ground_truth"}
├── model.py          加载 Base + LoRA；Reference log prob（关闭 Adapter）
├── rollout.py        Prompt → G 个 Completion（RolloutGroup）
├── reward.py         Completion → 0/1 Reward
├── logprob.py        逐 token log prob
├── advantage.py      Rewards → Advantages；是否有学习信号
├── grpo_loss.py      Ratio → Clip → KL → Loss
├── trainer.py        一次 train_step 的流程编排
├── evaluate.py       Greedy 评估、逐题结果、训练前后对比
├── main.py           入口：评估 → 训练 → 保存 → 评估
├── inference.py      加载训练后的 Adapter：单题推理 / 评估 / 合并导出
├── sanity_check.py   正确性检查（单元测试 + 模型断言）
├── requirements.txt
└── README.md         快速开始
```

### 3.2 模块职责与数据流

**原则：`trainer.py` 只负责编排，其他模块各管一件事。** 例如 `rollout.py` 不计算 reward，`advantage.py` 不做模型前向。以后改成多 Prompt Batch、换 Reward Model 或分布式采样时，模块边界不用变。

| 上游 | 下游 | 传递的数据 |
| --- | --- | --- |
| dataset | trainer | `prompt`（原始题目文本）、`ground_truth`（如 `"18"`） |
| rollout | trainer | `RolloutGroup`：`sequence_ids [G, P+L]`、`attention_mask`、`completion_mask [G, L]`、`completions` 文本、`prompt_len` |
| reward | trainer | `rewards: list[float]`（长度 G） |
| advantage | trainer | `advantages: Tensor[G]` |
| logprob / model | trainer | old / ref / current log prob，均为 `[G, L]` |
| grpo_loss | trainer | `loss` 及 `kl`、`ratio_mean`、`clip_frac` |
| trainer | main | `(metrics, rollout)`：数值指标 + 本组完整回答 |
| evaluate | main | `(metrics, samples)`：汇总指标 + 逐题结果 |

### 3.3 模型关系

```
Base Model（冻结）
    ├── LoRA Enabled  → Policy（可训练，参与 GRPO 更新）
    └── LoRA Disabled → Reference Policy（始终等于初始策略）
```

LoRA 的 B 矩阵初始化为 0，因此训练开始时 Policy 与 Reference 完全相同（初始 KL = 0）。Reference 通过 `with model.disable_adapter():` 获得，不占额外显存。

---

## 4. 关键实现细节

这些是"看起来能跑、实际上算错"最常见的地方。

| 细节 | 做法 | 位置 |
| --- | --- | --- |
| Prompt 格式 | 系统提示 `Please reason step by step, and put your final answer within \boxed{}.`（Qwen2.5 官方数学提示）+ chat template | `rollout.build_prompt_ids` |
| 一个 Group 的生成 | 把 prompt 复制 G 份，一次 `generate`；只有一条 Prompt，所以不需要左 padding | `rollout.generate_group` |
| 采样分布 = π_old | 显式设置 `top_k=0, repetition_penalty=1.0`，覆盖 Qwen `generation_config` 默认的 `top_k=20`、`repetition_penalty=1.05`，否则采样分布不是模型分布，ratio 不成立 | 同上 |
| Completion 掩码 | 保留到第一个 EOS（含），之后的 pad 全部为 0；pad 位置的 token 统一替换为 `pad_token_id` | `rollout.build_completion_mask` |
| 直接用 token ids | log prob 基于生成时的 token ids 计算，不对解码后的文本重新分词（重新分词可能与采样时的 token 不一致） | `trainer` |
| logits 移位 | `logits[:, t]` 预测 `token[t+1]`，所以取 `logits[:, P-1:-1]` 对应 `token[:, P:]` | `logprob.compute_log_probs` |
| 只算 Completion | 只对 Completion 段的 logits 做 `log_softmax`（float32），节省显存 | 同上 |
| Old log prob 的来源 | 更新前用同一模型重新前向，而不是用 `generate` 返回的分数（KV cache 下的数值与完整前向略有差异） | `trainer` |
| LoRA dropout = 0 | dropout 会让同一参数的两次前向结果不同，使 ratio 偏离 1 | `config.lora_dropout` |
| Gradient checkpointing | 开启时需要 `enable_input_require_grads()`，否则冻结的 embedding 之后 LoRA 收不到梯度 | `model.load_model` |
| 精度 | 支持 bf16 的 CUDA 卡用 bf16；其他（T4、V100、MPS、CPU）用 fp32，显存约翻倍 | `model.get_dtype` |
| 无信号跳过 | 组内 reward 全相同时 Advantage 全为 0，不做前向/反向 | `advantage.has_learning_signal` |
| 梯度异常保护 | 梯度出现 NaN/Inf 时放弃本次 `optimizer.step()`，记为跳过 | `trainer` |

**Reward 规则**（`reward.compute_reward`）：

1. 取最后一个 `\boxed{...}`（支持嵌套花括号，如 `\boxed{\frac{1}{2}}`）；没有则 reward = 0。
2. 去掉 `,`、`$`、`\$`、`%`、末尾句号后按数值比较（支持分数），相等为 1。
3. 不是纯数字（如 `\text{18}`）时交给 Math-Verify 判断等价；未安装则为 0。

**一个需要知道的性质**：每个 Group 只做一次更新，所以 Old 与 Current 是同一组参数，ratio 数值上恒为 1，clip 实际不会触发。但梯度 $\nabla_\theta \rho = \nabla_\theta \log\pi_\theta$ 与完整 GRPO 一致。如果以后对同一批 rollout 做多轮更新（多 Epoch 复用），ratio 和 clip 才会真正起作用。

---

## 5. 使用方法

所有命令都在 `GRPO/src/` 目录下执行（模块之间是平级导入，输出路径相对当前目录）。

### 5.1 环境

```bash
cd GRPO/src
pip install -r requirements.txt          # torch transformers peft datasets math-verify tqdm (swanlab 可选)

# 国内服务器（如 AutoDL）
export HF_HOME=/root/autodl-tmp/hf_cache    # 缓存放数据盘，系统盘通常只有 30GB
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1                 # 大文件默认走 Xet 后端，经镜像访问会 401，改用普通 HTTP
```

第一次运行会自动下载模型。GSM8K 默认读取仓库内的 `GRPO/data/gsm8k/{train,test}.parquet`，不需要联网；
需要从 HF Hub 下载时加 `--dataset-name openai/gsm8k`。

如果模型仍然下载失败，可以从 ModelScope 下载到本地目录，再用 `--model-name` 指向该目录：

```bash
pip install modelscope
modelscope download --model Qwen/Qwen2.5-1.5B-Instruct --local_dir /root/autodl-tmp/models/Qwen2.5-1.5B-Instruct
python main.py --model-name /root/autodl-tmp/models/Qwen2.5-1.5B-Instruct
```

### 5.2 本地（Mac / CPU）：验证代码能跑通

本地资源有限，**只验证代码路径，不看训练效果**。

```bash
python sanity_check.py --unit-only      # 纯张量测试，不加载模型，约 5 秒
python sanity_check.py                  # + tiny 模型上的 7 项断言，约 30 秒
python main.py --debug                  # 完整闭环，输出到 outputs_debug/，约 1 分钟
```

`--debug` 使用 `config.debug_config()`：tiny 随机模型、生成 32 token、训练 3 步、评估 3 题、关闭 gradient checkpointing。tiny 模型与 Qwen2.5 共用 tokenizer 和 chat template，所以代码路径与正式模型完全一致；但它答不对题，**每一步都会因"无学习信号"跳过更新**。参数更新这条路径由 `sanity_check.py` 第 7 项覆盖（人为构造交替的 1/0 reward）。

需要一个真实但较小的模型时：`python main.py --debug --model-name Qwen/Qwen2.5-0.5B-Instruct`。

### 5.3 服务器（GPU）：真实训练

```bash
# 1. 用正式模型做正确性检查
python sanity_check.py --model-name Qwen/Qwen2.5-1.5B-Instruct --max-new-tokens 128

# 2. 小规模试跑：确认显存、速度（看 train_log.jsonl 的 time 字段）
python main.py --max-steps 10 --eval-size 10 --output-dir outputs_smoke

# 3. 正式训练（后台运行，SSH 断开不中断）
nohup python main.py > train.log 2>&1 &
tail -f train.log
```

### 5.4 命令行参数

`main.py` 的参数会覆盖 `config.py` 中的默认值；其余超参数直接改 `config.py`。

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--debug` | 关 | 改用 `debug_config()` 作为基础配置 |
| `--model-name` | `Qwen/Qwen2.5-1.5B-Instruct` | HF 模型名或本地模型目录 |
| `--dataset-name` | `GRPO/data/gsm8k` | 本地 parquet 目录或 HF 数据集名 |
| `--max-steps` | 300 | 训练步数，每步 1 条 Prompt |
| `--group-size` | 4 | 每条 Prompt 的采样数 G |
| `--max-new-tokens` | 512 | Rollout 最大生成长度；Qwen2.5-1.5B 的解题过程常超过 256 |
| `--eval-max-new-tokens` | 512 | 评估时的最大生成长度 |
| `--learning-rate` | 1e-5 | 实测单次更新后 KL 约 1e-3，暂不需要调大，见第 7 章 |
| `--beta` | 0.01 | KL 系数 |
| `--eval-size` | 100 | 固定取 test 前 N 题 |
| `--output-dir` | `outputs` | |
| `--use-swanlab` | 关 | 同时把数值指标记录到 SwanLab |

`config.py` 中其余值：`temperature=1.0`、`top_p=1.0`、`epsilon=0.2`、`adv_eps=1e-4`、`max_grad_norm=1.0`、`lora_r=8`、`lora_alpha=16`、`lora_dropout=0`、LoRA 作用于全部 7 个线性层、`seed=42`。

### 5.5 使用训练后的模型

```bash
python inference.py --question "Janet has 3 apples and buys 5 more. How many apples?"
python inference.py --eval-size 500                    # 更多测试题，结果写入 outputs/eval_adapter.jsonl
python inference.py --merge-to outputs/merged_model    # 合并为完整模型，可直接 from_pretrained / vLLM
python inference.py --adapter-dir outputs_smoke/lora_adapter --question "..."   # 指定其他 Adapter
```

`inference.py` 从 `adapter_config.json` 中读取 Base Model 名称，自动加载 Base + Adapter。

---

## 6. 输出文件与日志

### 6.1 一次运行产生的文件

`main.py` 的执行顺序与产出：

```
训练前评估  → eval_before.jsonl
训练循环    → train_log.jsonl、rollouts.jsonl（每步追加一行，实时 flush，训练中途即可查看）
保存模型    → lora_adapter/
训练后评估  → eval_after.jsonl、eval_compare.jsonl
汇总        → summary.json
```

| 文件 | 粒度 | 回答什么问题 |
| --- | --- | --- |
| `train_log.jsonl` | 每步一行 | 每一步的奖励、Advantage、Loss、KL、梯度、参数是否更新 |
| `rollouts.jsonl` | 每步一行 | 同一条 Prompt 的 G 个回答具体是什么样 |
| `eval_before.jsonl` | 每题一行 | 训练前模型在每道测试题上的回答与对错 |
| `eval_after.jsonl` | 每题一行 | 训练后的回答与对错 |
| `eval_compare.jsonl` | 每题一行 | 哪些题训练后变好 / 变差 |
| `summary.json` | 一个文件 | 最终结论：准确率变化、有效更新次数、完整配置 |
| `lora_adapter/` | 目录 | 训练后的 LoRA 权重 + tokenizer |
| `eval_adapter.jsonl` | 每题一行 | 由 `inference.py --eval-size` 生成 |

### 6.2 终端输出

每一步打印一行：

```
step   12 | r=[1.0, 0.0, 1.0, 1.0] μ=0.75 σ=0.43 A=[0.5773, -1.7317, 0.5773, 0.5773] | len=187 | loss=-0.0000 kl=3.1e-05 grad_norm=2.4e-01 grad_nonzero=1.00 Δθ=1.2e-03 | updates=7 | 9.8s
step   13 | r=[1.0, 1.0, 1.0, 1.0] μ=1.00 σ=0.00 A=[0.0, 0.0, 0.0, 0.0] | len=164 | skip (no signal) | updates=7 | 7.1s
```

梯度出现 NaN/Inf 时，该行末尾会显示 `NON-FINITE GRAD, step skipped`。训练前后各打印一次 `[Eval before]` / `[Eval after]`，最后打印准确率变化和逐题状态计数。

### 6.3 `train_log.jsonl`：每步数值指标

所有步都有的字段：

| 字段 | 说明 |
| --- | --- |
| `step` | 第几步（从 0 开始） |
| `rewards` | G 个回答的奖励，如 `[1.0, 0.0, 1.0, 1.0]` |
| `reward_mean` / `reward_std` | 组内均值、总体标准差 |
| `advantages` | G 个 Advantage；跳过的步全为 0 |
| `completion_lengths` / `response_length` | 每个回答的 token 数 / 平均值 |
| `skipped` | 本步是否没有更新参数（无学习信号或梯度异常） |
| `num_updates` | 截至本步的有效更新次数 |
| `time` | 本步耗时（秒） |

只有发生更新的步才有的字段：

| 字段 | 说明 | 正常表现 |
| --- | --- | --- |
| `loss` | GRPO Loss | 每组只更新一次时接近 0（见第 4 章），**不能用来判断训练效果** |
| `kl` | 当前策略与 Reference 的 KL（掩码平均） | 从 0 开始缓慢上升 |
| `ratio_mean` | importance ratio 均值 | 恒为 1.0 |
| `clip_frac` | ratio 超出 [1-ε, 1+ε] 的 token 比例 | 恒为 0 |
| `grad_norm` | 裁剪前的总梯度范数 | 大于 0 的有限值；超过 `max_grad_norm`（1.0）的部分会被裁剪，记录的是裁剪前的值 |
| `grad_nonzero_frac` | 梯度不为零的 LoRA 张量占比 | **第一次更新约 0.5，之后约 1.0**（初始 lora_B = 0，因此 lora_A 第一步梯度为 0） |
| `grad_finite` | 梯度是否全为有限值 | true |
| `param_update_norm` | 本步 LoRA 参数变化量 ‖θ_after − θ_before‖ | 大于 0，**参数确实被更新的直接证据** |
| `lora_param_norm` | 全部 LoRA 参数的范数 | 随训练缓慢变化 |

### 6.4 `rollouts.jsonl`：每步的 G 个回答

```json
{
  "step": 12,
  "prompt": "Janet's ducks lay 16 eggs per day. ...",
  "ground_truth": "18",
  "reward_mean": 0.75,
  "reward_std": 0.433,
  "skipped": false,
  "samples": [
    {"predicted": "18", "reward": 1.0, "advantage": 0.5773, "length": 172, "completion": "Janet's ducks lay 16 eggs ... \\boxed{18}"},
    {"predicted": null, "reward": 0.0, "advantage": -1.7317, "length": 512, "completion": "..."}
  ]
}
```

`predicted` 为 `null` 表示回答里没有 `\boxed{}`，通常是被 `max_new_tokens` 截断（`length` 等于上限），或没有按格式输出。

### 6.5 评估文件

`eval_before.jsonl` / `eval_after.jsonl`（greedy 解码，每题一行）：

| 字段 | 说明 |
| --- | --- |
| `index` | 测试集中的序号（前后两次相同） |
| `question` / `ground_truth` | 题目 / 标准答案 |
| `predicted` | 抽取的 `\boxed{}` 内容 |
| `correct` | 是否答对 |
| `response_length` | 生成 token 数 |
| `completion` | 完整回答 |

`eval_compare.jsonl` 按 `index` 对齐前后两次结果：

| 字段 | 说明 |
| --- | --- |
| `status` | `fixed`（错→对）、`broken`（对→错）、`both_correct`、`both_wrong` |
| `predicted_before` / `predicted_after` | 前后抽取的答案 |
| `completion_before` / `completion_after` | 前后完整回答 |

### 6.6 `summary.json`

```json
{
  "eval_before": {"accuracy": 0.62, "mean_response_length": 198.4, "num_questions": 100},
  "eval_after":  {"accuracy": 0.65, "mean_response_length": 191.2, "num_questions": 100},
  "delta_accuracy": 0.03,
  "status_counts": {"both_correct": 58, "fixed": 7, "broken": 4, "both_wrong": 31},
  "num_steps": 300,
  "num_updates": 142,
  "config": { "...": "完整 GRPOConfig" }
}
```

（数值仅为格式示意，不是实测结果。）

### 6.7 常用查看命令（需要 `jq`）

```bash
# 只看发生更新的步：组内统计 + 梯度 + 参数变化
jq -c 'select(.skipped==false) | {step, rewards, reward_std, advantages, kl, grad_norm, grad_nonzero_frac, param_update_norm}' outputs/train_log.jsonl

# 有效更新比例
jq -s '[.[] | select(.skipped==false)] | length' outputs/train_log.jsonl

# 第 12 步的 G 个回答
jq 'select(.step==12)' outputs/rollouts.jsonl

# 组内有对有错的步：每个回答的答案、奖励、Advantage
jq -c 'select(.skipped==false) | {step, ground_truth, s: [.samples[] | {predicted, reward, advantage}]}' outputs/rollouts.jsonl

# 训练后变好 / 变差的题
jq 'select(.status=="fixed")  | {question, ground_truth, predicted_before, predicted_after}' outputs/eval_compare.jsonl
jq 'select(.status=="broken") | {question, ground_truth, predicted_before, predicted_after}' outputs/eval_compare.jsonl

# 训练前没有 \boxed{} 的比例（格式问题）
jq -s '[.[] | select(.predicted==null)] | length' outputs/eval_before.jsonl
```

---

## 7. 如何判断训练是否正常

**不能只看 Loss 下降。** 在本实现中 Loss 接近 0 是正常的（ratio 恒为 1，Advantage 组内均值为 0）。

### 7.1 训练前：`sanity_check.py`

| 检查 | 期望 |
| --- | --- |
| 单元测试 | Advantage `[1,0,1,0] → [1,-1,1,-1]`；Reward 解析（逗号、`\$`、多个 boxed、无 boxed）；EOS 掩码；padding 不产生梯度；ratio 超出范围时被截断、梯度为 0 |
| 1. Old ≈ 初始 Current | 最大差 < 1e-2 |
| 2. Policy ≈ Reference | 最大差 < 1e-2（LoRA B 初始为 0） |
| 3. 初始 ratio ≈ 1 | |
| 4. 初始 KL ≈ 0 | |
| 5. Backward 后 LoRA 有非零梯度 | |
| 6. Optimizer Step 后 LoRA 参数变化 | 且 Reference 的 log prob 不变 |
| 7. 完整 `train_step` | 不跳过、loss 有限、梯度有限且非零、`param_update_norm > 0`、回答数等于 G |

### 7.2 训练中：看 `train_log.jsonl`

| 现象 | 说明 | 处理 |
| --- | --- | --- |
| `param_update_norm > 0`、`kl` 缓慢上升 | 正常 | |
| `grad_nonzero_frac` 一直为 0 | 梯度没有传到 LoRA | 检查 gradient checkpointing 与 `enable_input_require_grads` |
| `param_update_norm` 极小、`kl` 几百步后仍 < 1e-6 | 学习率太小 | `--learning-rate 5e-5` 或 `1e-4`（LoRA 常用量级） |
| `kl` 快速增大、回答变得重复或乱码 | 更新过猛 | 降低学习率或增大 `--beta` |
| `skipped` 比例很高（如 > 50%） | 题目太简单（全对）或太难（全错），有效更新次数不足 | 增加步数；`--group-size 8` 对 GSM8K 基本无效（见 9.3），需要动态采样或按难度筛题 |
| 个别步 `kl` 突然升到 0.1 量级 | 组内有一个很短的错误回答，按回答取平均时它的每个 token 梯度被放大 | 偶发可忽略；频繁出现时改为按 token 归一化（见 9.4） |
| 大量 `length` 等于 `max_new_tokens` 且 `predicted` 为 `null` | 回答被截断，奖励被错判为 0 | 增大 `max_new_tokens` |

### 7.3 训练后：看 `summary.json` 与 `eval_compare.jsonl`

需要同时看：`delta_accuracy`、`num_updates`、`fixed` 与 `broken` 的数量、`mean_response_length` 的变化。

300 步、G=4 不保证准确率上升。小样本（100 题）下 ±3% 以内的变化可能只是噪声。如果没有提升，先用 7.2 的表区分是"没学到"（参数基本没变）还是"信号不足"（有效更新太少）。

---

## 8. 资源与时间估算

**实测**（AutoDL RTX 4080 32GB、bf16、G=4、生成上限 256 token，10 步试跑）：

| 项目 | 实测值 |
| --- | --- |
| 显存占用（`nvidia-smi` 快照） | 约 7.8 GB |
| 每个训练步 | 约 10 秒（跳过的步也约 10 秒，时间主要花在生成） |
| 每道评估题 | 约 10 秒 |
| 训练前 Accuracy（10 题） | 10%，平均回答长度 254.1，几乎全部被 256 截断 |
| 单次更新后的 KL | 约 1e-3（学习率 1e-5 下策略已有明显变化） |

据此把生成上限改为 512。下面的数值是在此基础上的估算：

**显存**（Qwen2.5-1.5B、bf16、G=4、生成 512 token）：

| 部分 | 估算 |
| --- | --- |
| Base Model 权重 | 约 3.1 GB |
| LoRA 参数 + AdamW 状态（约 920 万参数） | 约 0.15 GB |
| 训练时的 logits / log_softmax / 梯度（词表约 15 万） | 约 4～6 GB |
| 其他激活（gradient checkpointing）与 KV cache | 约 1～2 GB |
| **峰值** | **约 10～14 GB** |

推荐 24GB、支持 bf16 的卡（RTX 4090、A10、L4、3090、A100）。16GB 可以跑但余量小。T4、V100 不支持 bf16，会退回 fp32，显存约翻倍。

**时间**（RTX 4080 / 4090 / A10 量级，生成 512 token）：

| 阶段 | 估算 |
| --- | --- |
| 每个训练步 | 约 12～20 秒（主要是逐 token 生成，取决于回答实际长度） |
| 300 步 | 约 1～1.5 小时 |
| 一次评估（100 题，逐题 greedy） | 约 20～25 分钟 |
| **合计** | **约 2～2.5 小时** |

G 从 4 增加到 8 时，8 个回答是一起生成的，时间约增加 20～40%。

完整训练的实测耗时见 9.1：G=4 平均每步 14.5 秒，G=8 平均每步 15 秒。G=8 几乎没有变慢，因为训练后回答变短了。

---

## 9. 实验记录

两轮完整训练都在 AutoDL RTX 4080 32GB 上进行，模型为 Qwen2.5-1.5B-Instruct，评估集为 GSM8K 测试集前 100 题（greedy 解码）。两轮的训练前评估完全相同，都是 64%。

### 9.1 配置与结果

| 项目 | 第一轮（`results/run1_g4_lr1e-5/`） | 第二轮（`results/run2_g8_lr5e-5/`） |
| --- | --- | --- |
| 配置 | G=4、lr=1e-5、300 步 | G=8、lr=5e-5、400 步 |
| 其余参数 | β=0.01、生成上限 512、LoRA r=8 | 同左 |
| 训练耗时 | 72 分钟 | 100 分钟 |
| 有效更新 / 总步数 | 142 / 300 | 172 / 400 |
| 跳过：组内全对 / 全错 | 140 / 18 | 218 / 10 |
| KL（最后 50 步平均） | 约 0.004 | 约 0.03 |
| 每步参数变化 `Δθ` | 0.011 → 0.005 | 约 0.04～0.05 |
| **训练后准确率**（训练前 64%） | 66% | **72%** |
| 变好 / 变差的题 | 7 / 5 | 15 / 7 |
| 配对检验（McNemar）p 值 | 0.77 | 0.13 |

两轮的完整输出（日志、逐题评估、LoRA 权重）都保存在 `GRPO/results/` 下，文件格式与第 6 章相同。第二轮是目前最好的模型（`results/run2_g8_lr5e-5/lora_adapter/`）。`adapter_config.json` 里的基础模型路径是训练服务器上的本地目录，在其他机器上使用前要改成 `Qwen/Qwen2.5-1.5B-Instruct` 或本地模型目录。两轮训练后逐题对比：第二轮答对、第一轮答错的 11 题，反过来的 5 题。

### 9.2 错误类型拆解

把答错的题分成三类：没写 `\boxed{}`、被 512 截断、写了 `\boxed{}` 但算错。

| 评估集错误类型 | 训练前 | 第一轮后 | 第二轮后 |
| --- | --- | --- | --- |
| 没写 `\boxed{}` | 11 | 7 | **2** |
| 被 512 截断 | 6 | 6 | **2** |
| 写了 `\boxed{}` 但算错 | 25 | 27 | 26 |
| 平均回答长度 | 319 | 319 | **286** |

**结论：两轮的提升都主要来自格式和回答长度，解题能力的净提升很小。**

- 第二轮变好的 15 题中，6 题训练前是没写 `\boxed{}` 或被截断，9 题是改对了计算；但同时有 6 道原本答对的题被算错，所以"写了 `\boxed{}` 但算错"几乎没变。
- 训练采样（temperature=1.0）中没写 `\boxed{}` 的比例：第一轮从前 100 步的 20% 降到最后 100 步的 1%，其中大半回答以 "The answer is 16." 结尾，数字是对的。第一轮训练奖励从 0.53 升到 0.84，主要就是这个原因。
- 奖励函数本身可靠：服务器上 Math-Verify 生效，`45 \text{ minutes}` 这类带单位的答案能判对；第一轮 161 个"有 `\boxed{}` 但判 0"的回答中只有 1 个疑似误判。
- 100 题时标准误约 ±4.8%，第二轮的 +8% 还不算统计显著。

### 9.3 有效更新：增大 G 没有减少跳过

按"训练题正确率约 0.8"估算，G 从 4 增加到 8 时，组内全对的概率应从 \(0.8^4 \approx 41\%\) 降到 \(0.8^8 \approx 17\%\)。实际上第二轮全对跳过的比例是 54%，比第一轮的 47% 还高。

原因是题目的正确率分布接近两极：大部分题模型几乎稳对，少数题怎么都做不对，处在中间的题很少。对这类题，加大 G 不会产生学习信号。提高学习率之后模型更快变强，全对的组反而更多了。

### 9.4 稳定性：短错误回答引起 KL 尖峰

第二轮的 KL 整体平稳上升，没有失控，但出现了几次单步尖峰（第 353 步 0.159，第 369、373 步 0.05～0.07）。这几组里都有一个只有 48～82 token 的错误回答。

`grpo_loss.py` 先在每个回答内部按 token 取平均，再对 Group 取平均。回答越短，每个 token 分到的梯度越大，负 Advantage 的短回答会被集中惩罚，策略随之跳一步。这就是 Dr. GRPO 指出的长度偏差。

### 9.5 后续改进方向

只调命令行参数的收益已经基本到头：继续提高学习率，KL 尖峰会更大；继续增大 G，也不能减少跳过。下一步需要改代码，按收益排序：

| 优先级 | 改动 | 针对的问题 |
| --- | --- | --- |
| 1 | 动态采样（DAPO）：组内奖励全相同时换下一题重新采样，直到凑出有信号的组 | 9.3：一半以上的步没有更新 |
| 2 | Loss 改为按 token 归一化（Dr. GRPO）：所有有效 token 一起取平均 | 9.4：短错误回答引起 KL 尖峰 |
| 3 | 批量评估，并用完整测试集（1319 题） | 9.2：100 题测不出 ±5% 以内的变化；逐题评估约 13 秒一题，全量必须先改成批量 |
| 4 | 按难度筛训练题：训练前用基础模型给每题采样几次，只保留通过率 0.2～0.8 的题 | 与 1 互补，可减少动态采样的重采样开销 |
| 5 | 多题累积梯度：每步处理 4～8 道题再更新 | 单题梯度噪声大 |

---

## 10. 边界与后续扩展

第一版有意排除的内容，都不是 GRPO 算法本身的必要组成部分：

| 功能 | 当前 | 后续可扩展 |
| --- | --- | --- |
| Prompt 数量 | 每步 1 条 | 多 Prompt Batch（需要左 padding） |
| Rollout 复用 | 每组更新 1 次 | 多 Epoch 复用，此时 ratio / clip 才真正起作用 |
| 采样 | `model.generate` | vLLM / 独立 Sampling Server |
| 参数更新 | LoRA | Full Fine-tuning（需要单独的 Reference Model） |
| 奖励 | 正确性 0/1 | 格式奖励、长度惩罚、Reward Model |
| 硬件 | 单 GPU | 多 GPU、分布式通信 |
| 评估 | 逐题 greedy | Batch 评估、pass@k |

推荐的扩展顺序：调学习率、G 和生成长度这一步已经在第 9 章的两轮实验里完成；接下来按 9.5 的顺序做动态采样、按 token 归一化和批量评估；然后加多 Epoch 复用观察 clip 的作用；最后再考虑多 Prompt Batch 和 vLLM 等工程优化。
