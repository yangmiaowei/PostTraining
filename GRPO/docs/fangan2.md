# GRPO 最小实现 Demo：单条 Prompt、单 GPU、无通信

我建议把这个 Demo 定位为：

**基于 PyTorch + Transformers + PEFT，从零实现一个能够真实训练 GSM8K 数据集的单机单卡 GRPO。**

目标不是复现完整的工业级 RL 训练框架，而是亲自跑通 GRPO 的核心算法闭环：

```
Dataset
   ↓
Prompt
   ↓
Rollout：采样 G 个回答
   ↓
Reward：计算每个回答的奖励
   ↓
Log Probability：计算策略概率
   ↓
Advantage：计算组内优势
   ↓
GRPO Loss
   ↓
Backward
   ↓
Optimizer Step
   ↓
Policy 更新
   ↓
Evaluation：观察模型效果变化
```

先确定四个设计决策：

| 设计问题                 | 我的建议                    | 原因                                    |
| -------------------- | ----------------------- | ------------------------------------- |
| 是否使用 LoRA            | 使用                      | 降低显存需求，方便真实训练                         |
| 是否使用 Batch           | 不使用                     | 一次只处理一个 Prompt                        |
| 是否使用通信               | 不使用                     | 单 GPU，不需要 PyTRIO、Ray、DeepSpeed 等分布式组件 |
| 是否使用 Reference Model | 使用逻辑上的 Reference Policy | 保留经典 GRPO 的 KL 约束                     |

这里有一个容易混淆的地方：

**不使用 Batch，不代表 GRPO 只生成一个回答。**

GRPO 的 Group 本身就是算法的核心。对于一个 Prompt，必须采样多个回答，才能计算组内相对优势。

例如：

```
Prompt: 计算 15 × 23

回答 1：345       Reward = 1
回答 2：335       Reward = 0
回答 3：345       Reward = 1
回答 4：350       Reward = 0

Group = 4 个回答
```

这里始终只有一条 Prompt，但有 4 个 Completion。

这不是多个 Prompt 组成的训练 Batch，而是一个 Prompt 对应的 Group。

---

# 一、是否需要 LoRA？

(建议使用 LoRA)

首先区分两个问题：

1. GRPO 算法是否要求 LoRA？
2. 这个 Demo 是否适合使用 LoRA？

答案分别是：不要求、适合。

## 1. GRPO 不依赖 LoRA

GRPO 优化的是策略模型的参数：

\\[ \theta \leftarrow \theta - \eta \nabla\_\theta \mathcal{L}\_{GRPO} \\]

理论上可以采用：

- Full Fine-tuning：更新模型全部参数。
- LoRA Fine-tuning：只更新低秩适配器参数。

两种方式都可以实现 GRPO。

LoRA 只是参数高效微调技术，不是 GRPO 算法的组成部分。

## 2. 为什么这个 Demo 选择 LoRA？

主要是工程上的考虑：

| 比较        | Full Fine-tuning | LoRA       |
| --------- | ---------------- | ---------- |
| 基础模型参数    | 全部更新             | 冻结         |
| 额外参数      | 无                | 少量 Adapter |
| 显存需求      | 较高               | 较低         |
| 代码复杂度     | 较低               | 稍高         |
| 适合单卡 Demo | 取决于模型规模          | 更适合        |

对于学习 GRPO，LoRA 不会改变核心算法逻辑。

你只需要额外理解：

- Base Model：基础模型，冻结。
- LoRA Adapter：可训练参数。
- Policy Model：Base Model + 当前 Adapter。
- Reference Policy：关闭 Adapter 后的基础模型。

特别是最后一点。

如果使用 LoRA 初始化策略模型，那么可以直接使用同一个基础模型作为 Reference Policy：

```
Base Model（冻结）
    │
    ├── Adapter Enabled
    │       ↓
    │   Policy Model
    │       ↓
    │   参与 GRPO 更新
    │
    └── Adapter Disabled
            ↓
        Reference Policy
            ↓
        始终保持初始策略
```

这样就不需要额外加载一份完整的 Reference Model，节省显存。

注意：Reference Policy 必须保持固定，不能随着 Policy 的更新而变化。

---

# 二、什么是 Log Probability？

这是 GRPO 中非常重要的概念，建议在实现之前彻底理解。

## 1. Probability：概率

假设模型正在生成：

```
Prompt: 计算 15 × 23

模型生成的第一个 Token：345
```

模型实际上不是直接生成完整答案，而是根据前面的上下文，预测下一个 Token 的概率分布。

例如：

| Token | Probability |
| ----- | ----------- |
| 345   | 0.8         |
| 335   | 0.1         |
| 350   | 0.05        |
| 其他    | 0.05        |

那么生成 Token `345` 的概率就是：

\\[ P(345\mid Prompt)=0.8 \\]

## 2. Log Probability：对数概率

Log Probability 就是概率取自然对数：

\\[ \log P(x) \\]

例如：

\\[ P(x)=0.8 \\]

那么：

\\[ \log P(x)=\ln(0.8)\approx -0.223 \\]

为什么使用 Log Probability？

主要有三个原因：

**第一，避免数值下溢。**

一个句子可能由几十、几百个 Token 组成。

假设每个 Token 的概率都是 0.1：

\\[ P(x)=0.1^{100} \\]

概率会变得非常小。

使用 Log Probability 后：

\\[ \log P(x)=100\log(0.1) \\]

就更容易进行数值计算。

**第二，将概率乘法转化为加法。**

假设模型生成了三个 Token：

```
345 是答案
```

其生成概率为：

\\[ P(y\mid x) = P(y_1\mid x) P(y_2\mid x,y_1) P(y_3\mid x,y_1,y_2) \\]

取对数：

\\[ \log P(y\mid x) = \sum\_{t=1}^{3} \log P(y_t\mid x,y\_{\<t}) \\]

**第三，GRPO 需要通过 Log Probability 计算策略更新比例。**

这才是它在 GRPO 中最重要的用途。

## 3. Log Probability 在 GRPO 中的作用

GRPO 需要比较：

- Old Policy：生成回答时使用的旧策略。
- Current Policy：当前正在训练的新策略。

计算：

\\[ r_t(\theta)= \frac{ \pi\_\theta(y_t\mid x,y\_{\<t}) }{ \pi\_{\theta\_{old}}(y_t\mid x,y\_{\<t}) } \\]

利用对数性质：

\\[ r_t(\theta)= \exp\left( \log\pi\_\theta(y_t\mid x,y\_{\<t}) - \log\pi\_{\theta\_{old}}(y_t\mid x,y\_{\<t}) \right) \\]

所以我们只需要计算 Log Probability，就能得到策略概率比。

例如：

| 项目                      | 数值                       |
| ----------------------- | ------------------------ |
| Old Log Probability     | -0.5                     |
| Current Log Probability | -0.3                     |
| 两者差值                    | 0.2                      |
| Probability Ratio       | \\(e^{0.2}\approx1.22\\) |

这意味着：

当前策略生成这个 Token 的概率，是旧策略的约 1.22 倍。

因此：

**Log Probability 是 GRPO 计算 Importance Ratio 的基础。**

另外，实现时需要注意：

- Rollout 阶段计算 Old Log Probability。
- 训练阶段重新计算 Current Log Probability。
- Current Log Probability 必须保留计算图，才能反向传播。
- Old Log Probability 必须停止梯度。
- 只对 Completion 部分计算 Log Probability，不对 Prompt 部分计算。

---

# 三、Demo 的整体技术方案

## 1. 推荐技术选型

我建议使用下面这套组合：

| 组件                              | 选择                        |
| ------------------------------- | ------------------------- |
| Framework                       | PyTorch                   |
| Model                           | Transformers              |
| Parameter Efficient Fine-tuning | PEFT + LoRA               |
| Dataset                         | GSM8K                     |
| Reward                          | Rule-based Reward         |
| Math Verification               | Math-Verify               |
| Logging                         | SwanLab（可选）               |
| Training                        | 单 GPU、单 Prompt 迭代         |
| Sampling                        | Transformers `generate()` |

模型推荐：

**Qwen2.5-1.5B-Instruct**

适合作为单卡 GRPO 学习模型，规模相对适中。

模型地址：Qwen/Qwen2.5-1.5B-Instruct

选择它的原因：

- 模型规模不大，比较容易在单 GPU 上完成训练。
- 是 Instruction Model，可以直接输入数学问题。
- 可以通过 GSM8K 检查回答正确率。
- 能使用 LoRA 训练，不需要全量微调。

GSM8K 是一个适合这个 Demo 的数学推理数据集。

数据结构大致如下：

```
{
  "question": "Janet's ducks lay 16 eggs per day. ...",
  "answer": "She sells 16 * 3 = 48 eggs. #### 48"
}
```

训练时：

- `question`：作为 Prompt。
- `answer`：提取标准答案，作为 Ground Truth。
- 模型生成 Completion。
- Reward Function 判断生成答案是否正确。

建议第一版配置：

```
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"DATASET_NAME = "gsm8k"DATASET_CONFIG = "main"GROUP_SIZE = 4MAX_NEW_TOKENS = 256LEARNING_RATE = 1e-5LORA_R = 8LORA_ALPHA = 16EPSILON = 0.2BETA = 0.01MAX_STEPS = 300
```

这里的 `GROUP_SIZE=4` 是每条 Prompt 的采样数量，不是训练 Batch Size。

如果显存和采样效果允许，可以增加到 8。GSM8K 的正确率奖励比较稀疏，Group 太小容易出现所有回答奖励相同的情况。

## 2. GRPO 的经典阶段划分

建议将 GRPO 拆成以下八个阶段：

1. **Dataset Preparation**

   加载 GSM8K，取得 Prompt 和 Ground Truth。
2. **Rollout Generation**

   使用当前 Policy 对同一 Prompt 采样 G 个 Completion。
3. **Reward Calculation**

   对 G 个回答进行正确性验证，计算 Reward。
4. **Log Probability Calculation**

   计算 Old Policy 和 Reference Policy 的 Log Probability。
5. **Advantage Estimation**

   使用 Group 内的 Reward 均值和标准差计算 Advantage。
6. **GRPO Loss Calculation**

   计算 Importance Ratio、Clipped Surrogate Objective 和 KL Penalty。
7. **Optimization**

   Backward、Gradient Clipping、Optimizer Step。
8. **Evaluation**

   在固定测试集上计算准确率，观察训练效果。

这八个阶段就是 Demo 的核心架构。

---

# 四、Python 文件设计

建议第一版采用下面的目录结构。

```
grpo-demo/
│
├── config.py
│
├── dataset.py
│
├── model.py
│
├── rollout.py
│
├── reward.py
│
├── logprob.py
│
├── advantage.py
│
├── grpo_loss.py
│
├── trainer.py
│
├── evaluate.py
│
├── main.py
│
├── outputs/
│
└── README.md
```

我特意没有把所有逻辑都写进 `trainer.py`。

因为这个项目的学习目的之一，就是让你能够清楚地知道 GRPO 的每个阶段分别做什么。

下面逐个说明。

## 1. config.py：配置管理

负责保存整个 Demo 的超参数。

```
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"DATASET_NAME = "gsm8k"DATASET_CONFIG = "main"GROUP_SIZE = 4LEARNING_RATE = 1e-5MAX_STEPS = 300EPSILON = 0.2BETA = 0.01LORA_R = 8LORA_ALPHA = 16LORA_DROPOUT = 0.05MAX_NEW_TOKENS = 256
```

职责：

- 模型配置。
- 数据集配置。
- GRPO 超参数。
- LoRA 参数。
- 训练参数。

不包含任何算法实现。

## 2. dataset.py：数据集处理

负责加载和处理 GSM8K。

核心函数：

```
def load_dataset():    ...def get_prompt(example):    ...def get_ground_truth(example):    ...
```

输出：

```
{    "prompt": "Janet's ducks lay 16 eggs per day...",    "ground_truth": "48"}
```

这里先不引入 DataLoader 的 Batch 机制。

每次只取一条数据：

```
for example in train_dataset:    prompt = example["prompt"]    ground_truth = example["ground_truth"]
```

## 3. model.py：模型加载与策略管理

负责：

- 加载基础模型。
- 加载 Tokenizer。
- 添加 LoRA。
- 设置训练参数。
- 获取 Policy 和 Reference Policy。

核心函数：

```
def load_model():    ...def get_policy_model():    ...def get_reference_log_probs():    ...
```

模型关系：

```
Base Model
    │
    ├── LoRA Enabled
    │       ↓
    │   Policy Model
    │       ↓
    │   可训练
    │
    └── LoRA Disabled
            ↓
        Reference Policy
            ↓
        冻结
```

需要特别说明：

这里的 Reference Policy 不是另一个独立的训练模型，而是通过关闭 LoRA Adapter 得到的初始基础策略。

这样可以节省显存。

## 4. rollout.py：Rollout Generation

(GRPO 核心阶段)

负责使用当前 Policy 生成一组回答。

核心函数：

```
def generate_group(    model,    tokenizer,    prompt,    group_size,):    ...
```

执行过程：

```
Prompt
  │
  ├── Generate → Completion 1
  ├── Generate → Completion 2
  ├── Generate → Completion 3
  └── Generate → Completion 4
```

输出：

```
[    "The answer is 345.",    "The answer is 335.",    "The answer is 345.",    "The answer is 350."]
```

这里使用：

```
model.generate()
```

生成阶段使用 `torch.no_grad()`，不需要保留反向传播计算图。

注意：采样时的 temperature、top_p 等参数应在整个 Group 内保持一致。

## 5. reward.py：Reward Calculation

负责计算每个 Completion 的奖励。

核心函数：

```
def compute_reward(    completion,    ground_truth,):    ...
```

第一版只需要一个规则奖励：

```
reward = 1.0  # 答案正确reward = 0.0  # 答案错误
```

例如：

| Completion | Ground Truth | Reward |
| ---------- | ------------ | ------ |
| 345        | 345          | 1.0    |
| 335        | 345          | 0.0    |
| 345        | 345          | 1.0    |
| 350        | 345          | 0.0    |

建议使用 Math-Verify 或 GSM8K 答案提取规则完成验证，而不是直接字符串比较，因为模型可能输出推导过程、LaTeX 或带格式的答案。

这一版不需要训练 Reward Model。

这也是 RLVR（Reinforcement Learning with Verifiable Rewards）的一个典型场景。

## 6. logprob.py：Log Probability Calculation

(GRPO 核心阶段)

这是整个 Demo 中最值得认真实现的文件之一。

负责计算：

1. Old Policy Log Probability。
2. Current Policy Log Probability。
3. Reference Policy Log Probability。

核心函数：

```
def compute_log_probs(    model,    tokenizer,    prompt,    completion,    requires_grad=False,):    ...
```

具体计算过程：

```
Prompt + Completion
        │
        ↓
    Tokenizer
        │
        ↓
    Input IDs
        │
        ↓
    Model Forward
        │
        ↓
      Logits
        │
        ↓
    Log Softmax
        │
        ↓
Gather 对应生成 Token 的概率
        │
        ↓
    Log Probabilities
```

核心 PyTorch 操作：

```
log_probs = torch.log_softmax(logits, dim=-1)token_log_probs = log_probs.gather(    dim=-1,    index=target_ids.unsqueeze(-1),).squeeze(-1)
```

这里有一个容易忽略的细节：

模型输出的 `logits[:, t, :]` 对应的是下一个 Token 的预测分布，因此实际计算时要正确处理 logits 和 target_ids 的移位关系。

另外，需要通过 Response Mask 排除 Prompt 部分。

最终：

```
old_log_probs = ...current_log_probs = ...ref_log_probs = ...
```

三者的数据形状都是与 Completion Token 对应的序列，而不是单个标量。

具体来说：

- Old：生成阶段记录，停止梯度。
- Current：训练阶段重新计算，保留梯度。
- Reference：冻结策略计算，停止梯度。

## 7. advantage.py：Advantage Estimation

(GRPO 核心阶段)

负责计算组内 Advantage。

核心函数：

```
def compute_advantages(rewards):    ...
```

GRPO 的经典组内标准化：

\\[ A_i = \frac{r_i-\operatorname{mean}(r)} {\operatorname{std}(r)+\epsilon} \\]

例如：

```
rewards = [1.0, 0.0, 1.0, 0.0]
```

计算：

\\[ \mu = 0.5 \\]\\[ \sigma = 0.5 \\]

得到：

```
advantages = [     1.0,    -1.0,     1.0,    -1.0]
```

这里每个 Completion 对应一个 Advantage。

在 GRPO 中，这个标量会广播到对应 Completion 的各个 Token 上，参与策略优化。

注意：如果 Group 内所有 Reward 相同，那么标准化后 Advantage 都为 0。这种情况下应该跳过这次无有效学习信号的更新，避免无意义的梯度计算。

## 8. grpo_loss.py：GRPO Loss

(最重要的算法实现)

这是 GRPO 算法真正发生优化的地方。

核心函数：

```
def compute_grpo_loss(
    current_log_probs,
    old_log_probs,
    ref_log_probs,
    advantages,
):
    ...
```

主要包含三个部分：

**第一部分：Importance Ratio**

\\[ r_t(\theta)= \exp( \log\pi\_\theta- \log\pi\_{\theta\_{old}} ) \\]

**第二部分：Clipped Surrogate Objective**

\\[ L\_{\text{clip}} = \min\left( r_t A_i, \operatorname{clip}(r_t,1-\epsilon,1+\epsilon)A_i \right) \\]

**第三部分：KL Penalty**

为了避免当前策略偏离初始 Reference Policy 过远，引入 KL 约束。

一种常用的非负 KL 估计形式是：

\\[ D\_{KL} \approx \exp(\log\pi\_{ref}-\log\pi\_\theta) -(\log\pi\_{ref}-\log\pi\_\theta)-1 \\]

最终 Loss：

\\[ \mathcal{L}\_{GRPO} = -\mathbb{E}[L\_{\text{clip}}] +\beta D\_{KL} \\]

注意：

这里的期望需要对有效 Completion Token 做 Mask 后归一化，不能把 Prompt Token 也算进去。

另外，GRPO 的 Loss 是要最小化的，所以 Surrogate Objective 前面有负号。

## 9. trainer.py：训练流程编排

负责把前面所有模块串联起来。

它不应该重新实现 Reward、Advantage 或 Loss，只负责组织训练步骤。

核心函数：

```
def train_step(
    model,
    tokenizer,
    optimizer,
    example,
):
    ...
```

执行：

```
1. 取得 Prompt 和 Ground Truth

2. Rollout
   生成 G 个 Completion

3. Reward
   计算 G 个 Reward

4. Log Probability
   计算 Old Log Probability
   计算 Reference Log Probability

5. Advantage
   计算组内 Advantage

6. Optimization Forward
   计算 Current Log Probability

7. GRPO Loss
   计算最终 Loss

8. Backward
   loss.backward()

9. Optimizer
   optimizer.step()
```

这里有个重要的顺序问题：

**Old Log Probability 必须在更新 Policy 之前计算。**

否则就无法正确构造 Importance Ratio。

每条 Prompt 的 Group 完成一次更新后，再读取下一条 Prompt。

第一版可以使用每个 Group 一次 optimizer step，不需要额外的多轮 Epoch 复用。

## 10. evaluate.py：模型效果评估

负责比较训练前后的模型效果。

核心函数：

```
def evaluate(
    model,
    tokenizer,
    test_dataset,
):
    ...
```

建议记录：

| 指标                   | 含义                  |
| -------------------- | ------------------- |
| Accuracy             | GSM8K 答案正确率         |
| Mean Reward          | 平均奖励                |
| Loss                 | GRPO Loss           |
| Mean Response Length | 平均生成长度              |
| KL                   | 策略与 Reference 的偏离程度 |

建议在训练开始之前评估一次，训练结束之后再评估一次。

这样才能回答一个最重要的问题：

**经过 GRPO 更新，模型在 GSM8K 上的数学推理表现是否发生了变化？**

---

## 11. main.py：程序入口

负责：

- 初始化配置。
- 加载模型。
- 加载数据集。
- 创建 Optimizer。
- 启动训练。
- 保存模型。
- 执行最终评估。

核心结构：

```
def main():    # 1. Load configuration    config = ...    # 2. Load model and tokenizer    model, tokenizer = ...    # 3. Load dataset    train_dataset, test_dataset = ...    # 4. Create optimizer    optimizer = ...    # 5. Evaluate before training    evaluate(...)    # 6. Training loop    for step, example in enumerate(train_dataset):        train_step(            model=model,            tokenizer=tokenizer,            optimizer=optimizer,            example=example,        )        if step >= config.MAX_STEPS:            break    # 7. Save model    ...
```

---

# 五、所有文件之间如何交互？

这是整个项目最重要的架构图。

建议将它作为 GRPO Demo 的 README 核心流程图。

**main.py**

程序入口、初始化、训练启动、最终评估

**config.py**

超参数

**model.py**

Policy / Reference

**dataset.py**

GSM8K → Prompt + Ground Truth

## trainer.py

组织一次 GRPO Training Step

**rollout.py**

Prompt → G Completions

**reward.py**

Completions → Rewards

**logprob.py**

Old / Current / Reference Log Probabilities

**advantage.py**

Rewards → Advantages

**grpo_loss.py**

Ratio → Clipping → KL → Loss

**Backward + Optimizer Step**

更新 LoRA Adapter

**evaluate.py**

训练前后 GSM8K Accuracy 对比

### 模块之间的数据传递

| 上游模块      | 下游模块    | 传递的数据                |
| --------- | ------- | -------------------- |
| dataset   | trainer | Prompt、Ground Truth  |
| rollout   | trainer | Completions          |
| reward    | trainer | Rewards              |
| logprob   | trainer | 三种 Log Probabilities |
| advantage | trainer | Advantages           |
| grpo_loss | trainer | Loss                 |
| trainer   | model   | 更新后的 Adapter 参数      |
| evaluate  | main    | Accuracy 等指标         |

这里有一个架构上的原则：

**trainer.py 是流程编排器，其他文件负责具体算法或功能。**

不要让 `rollout.py` 自己计算 Reward，也不要让 `advantage.py` 负责模型前向计算。

这样以后扩展成 Batch、分布式采样或者更换 Reward Model 时，模块边界仍然清晰。

# 六、一次完整 GRPO 训练的实际执行过程

假设 GSM8K 中取出一道数学题。

```
Step 1
================================

Prompt:
Janet's ducks lay 16 eggs per day.
How many eggs do they lay in 3 days?

Ground Truth:
48
```

**Step 1：Rollout**

```
completions = generate_group(    prompt=prompt,    group_size=4,)
```

生成四个回答。

**Step 2：Reward**

```
rewards = [    compute_reward(c, ground_truth)    for c in completions]
```

结果：

```
[1.0, 0.0, 1.0, 0.0]
```

**Step 3：Log Probability**

计算：

```
old_log_probs = ...ref_log_probs = ...
```

注意，这两个量都在本次参数更新之前计算。

**Step 4：Advantage**

```
advantages = compute_advantages(rewards)
```

得到：

```
[1.0, -1.0, 1.0, -1.0]
```

**Step 5：Current Policy Forward**

重新将四个 Completion 输入当前 Policy：

```
current_log_probs = ...
```

这里需要保留梯度。

**Step 6：GRPO Loss**

```
loss = compute_grpo_loss(    current_log_probs,    old_log_probs,    ref_log_probs,    advantages,)
```

**Step 7：Optimization**

```
optimizer.zero_grad()loss.backward()torch.nn.utils.clip_grad_norm_(    trainable_parameters,    max_norm=1.0,)optimizer.step()
```

至此，一条 Prompt 对应的一次 GRPO 更新完成。

继续取下一条 Prompt。

---

# 七、第一版 Demo 的边界

我建议明确限制第一版的功能，不要让它逐渐膨胀成一个训练框架。

| 功能        | 第一版                   | 后续版本               |
| --------- | --------------------- | ------------------ |
| Prompt 数量 | 每次 1 条                | 多 Prompt Batch     |
| Group     | G=4                   | 可配置                |
| Sampling  | Transformers generate | vLLM               |
| Model     | 单个模型                  | 多模型                |
| Training  | 单 GPU                 | 多 GPU              |
| 通信        | 无                     | 分布式通信              |
| 参数更新      | LoRA                  | Full Fine-tuning   |
| Reward    | GSM8K 规则奖励            | 多种 Reward          |
| Optimizer | AdamW                 | 其他优化器              |
| 训练轮次      | 每组一次更新                | 多 Epoch 复用 Rollout |

尤其是：

- 不需要 PyTRIO。
- 不需要 ZeroMQ。
- 不需要 Ray。
- 不需要 DeepSpeed。
- 不需要 NCCL / Gloo。
- 不需要独立的 Sampling Server。
- 不需要 Reward Model。

这些都是有意排除的内容，不是 GRPO 最小实现的必要组成部分。

## 八、如何证明 Demo 真正产生了效果？

不能仅仅以 Loss 下降作为成功标准。

建议设计三个实验结果：

**实验 A：训练前评估**

在 GSM8K 测试集固定抽取 100 道题，计算初始 Accuracy。

---

**实验 B：GRPO 训练**

- 使用 GSM8K 训练集。
- 每条 Prompt 采样 4 个回答。
- 每个 Group 完成一次参数更新。
- 训练 300 个 Step。
- 记录 Reward、Loss、KL。

---

**实验 C：训练后评估**

使用同样的 100 道测试题、相同的生成配置，计算 Accuracy。

比较：

\\[ \Delta Accuracy = Accuracy\_{after}-Accuracy\_{before} \\]

需要客观说明：300 Step 不保证准确率一定上升。小模型的 GSM8K 正确率奖励比较稀疏，可能出现 Group 奖励完全相同、有效更新次数不足、训练波动等情况。

因此还要记录：

- 有效更新次数（Advantage 非零的 Group 数量）。
- Reward 分布。
- KL 变化。
- 训练前后的 Accuracy。

这样才能判断究竟是 GRPO 没有学到东西，还是采样和奖励信号不足。

---

# 九、最终推荐的开发顺序

不要一次性写完所有文件。我建议按算法依赖顺序开发。

| 顺序 | 文件           | 完成标准                   |
| -- | ------------ | ---------------------- |
| 1  | config.py    | 配置可运行                  |
| 2  | dataset.py   | 成功读取 GSM8K             |
| 3  | model.py     | 加载模型、添加 LoRA           |
| 4  | rollout.py   | 一条 Prompt 生成 4 个回答     |
| 5  | reward.py    | 正确判断数学答案               |
| 6  | logprob.py   | 正确计算三种 Log Probability |
| 7  | advantage.py | 正确计算组内 Advantage       |
| 8  | grpo_loss.py | Loss 数值正确、可反向传播        |
| 9  | trainer.py   | 完成一次真实参数更新             |
| 10 | evaluate.py  | 得到训练前后 Accuracy        |
| 11 | main.py      | 完整训练闭环                 |

其中，最值得单独测试的是 `logprob.py` 和 `grpo_loss.py`。

建议给它们增加几个断言：

1. Old Policy 与初始 Current Policy 的 Log Probability 应基本一致。
2. 初始 Policy 与 Reference Policy 的 Log Probability 应基本一致（LoRA 初始 Adapter 为零时）。
3. 初始 Importance Ratio 应接近 1。
4. 初始 KL 应接近 0。
5. Backward 后 LoRA 参数应存在非零梯度。
6. Optimizer Step 后 LoRA 参数确实发生变化。

这几个测试能帮助你排除很多看似训练成功、实际没有正确更新策略的错误。

**最后，我对这个 Demo 的定位是：**

它不是一个简化版 TRL 调用示例，而是一个真正从模型生成、概率计算、奖励计算、优势估计、策略损失到梯度更新的 GRPO 实现。

你之前已经接触了 PyTRIO、远程 Sampling 和训练基础设施。这次恰好反过来：把这些基础设施全部拿掉，只留下算法本身。

先把这套代码控制在约 300～500 行核心实现，真正跑通一次训练，再考虑工程化扩展。这样更符合你想亲自理解 PostTraining 算法，而不是只会调用 Trainer 的学习目标。

重新加载回复