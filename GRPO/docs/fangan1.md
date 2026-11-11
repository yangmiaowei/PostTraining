如果不使用 PyTRIO，通常会采用 Transformers + TRL + PEFT + vLLM + PyTorch 来实现同样的 GRPO 训练流程。

不过，如果你的目的是理解 GRPO 的底层实现，我更建议你把 PyTRIO 的封装拆开，自己用 PyTorch、Transformers 和 vLLM 实现。

两种方案的区别：

- TRL 方案：框架替你实现大部分 GRPO 训练逻辑，适合快速训练。
- 原生 PyTorch 方案：自己管理 Rollout、Log Probability、Advantage、Loss、梯度更新，适合学习算法和实现细节。

## 1. PyTRIO 函数与常见开源组件的对应关系

先看你这份代码中每个函数在本地训练架构中对应什么。

| PyTRIO 实现                                | 常见本地实现                             |
| ---------------------------------------- | ---------------------------------- |
| `trio.ServiceClient()`                   | Transformers / vLLM 初始化            |
| `create_lora_training_client()`          | Transformers + PEFT                |
| `get_tokenizer()`                        | `AutoTokenizer.from_pretrained()`  |
| `SamplingParams()`                       | vLLM `SamplingParams`              |
| `save_weights_and_get_sampling_client()` | 同步训练模型权重到独立 vLLM 推理模型              |
| `run_rollout_group()`                    | vLLM.generate() + Reward 计算        |
| `build_grpo_datum()`                     | 自己组织训练 Tensor                      |
| `forward_backward()`                     | PyTorch forward + loss.backward()  |
| `forward_backward_custom()`              | 自定义 PyTorch Loss + loss.backward() |
| `optim_step()`                           | `torch.optim.AdamW.step()`         |
| `save_weights_for_sampler()`             | `save_pretrained()`                |
| `swanlab.log()`                          | SwanLab 实验记录                       |

这里有个重要区别：PyTRIO 把训练和采样封装成了两个客户端，而本地实现通常也会把它们拆成两个逻辑模块，但不一定是两个独立模型实例。

## 2. 如果自己实现，每个模块通常怎么写？

推荐的技术栈：

| 模块                 | 技术                        |
| ------------------ | ------------------------- |
| 模型加载               | Hugging Face Transformers |
| LoRA               | PEFT                      |
| 数据集                | Hugging Face Datasets     |
| Rollout / Sampling | vLLM                      |
| Tensor 运算          | PyTorch                   |
| 优化器                | PyTorch AdamW             |
| 混合精度               | BF16                      |
| 训练调度               | Accelerate                |
| 实验记录               | SwanLab                   |

下面按照你原来的 `main()` 执行顺序展开。

### ① 初始化模型和 Tokenizer

原代码：

```
service_client = trio.ServiceClient()training_client = service_client.create_lora_training_client(    base_model=config.base_model,    rank=config.lora_rank,)tokenizer = training_client.get_tokenizer()
```

常见实现：

```
import torchfrom transformers import AutoTokenizer, AutoModelForCausalLMfrom peft import LoraConfig, get_peft_modeltokenizer = AutoTokenizer.from_pretrained(config.base_model)model = AutoModelForCausalLM.from_pretrained(    config.base_model,    torch_dtype=torch.bfloat16,    device_map="auto",)lora_config = LoraConfig(    r=config.lora_rank,    lora_alpha=16,    target_modules=["q_proj", "v_proj"],    task_type="CAUSAL_LM",)model = get_peft_model(model, lora_config)
```

这里：

- Transformers 加载基础模型。
- PEFT 在基础模型上添加 LoRA Adapter。
- 基础模型参数冻结，只训练 LoRA 参数。

### ② 初始化 Sampling

原代码：

```
sampling_params = trio.SamplingParams(    max_tokens=config.max_tokens,    temperature=config.temperature,    top_p=config.top_p,    stop=get_stop_sequences(tokenizer),)
```

常见实现：

```
from vllm import LLM, SamplingParamssampling_params = SamplingParams(    max_tokens=config.max_tokens,    temperature=config.temperature,    top_p=config.top_p,)sampler = LLM(    model=config.base_model,    enable_lora=True,)
```

这里需要注意：vLLM 的推理模型必须能够使用当前训练出来的 LoRA 权重。实际实现需要进行 LoRA Adapter 加载或权重同步，不能一直使用初始模型权重。

### ③ Rollout：生成一组回答

原代码：

```
rollout_samples = run_rollout_group(    sampling_client=sampling_client,    tokenizer=tokenizer,    prompt_tokens=prompt_tokens,    ground_truth=ground_truth,    sampling_params=sampling_params,    group_size=config.group_size,)
```

本地可以使用：

```
def run_rollout_group(    sampler,    prompt,    ground_truth,    sampling_params,    group_size,):    outputs = sampler.generate(        [prompt] * group_size,        sampling_params,    )    samples = []    for output in outputs[0].outputs:        completion = output.text        tokens = output.token_ids        reward = compute_reward(            completion,            ground_truth,        )        samples.append({            "completion": completion,            "tokens": tokens,            "reward": reward,        })    return samples
```

这里就是 GRPO 的 Rollout 阶段：

1. 输入一道题。
2. 通过当前策略生成 G 个回答。
3. 对每个回答计算 Reward。
4. 保存生成的 Token 和对应的概率信息。

注意： 上面的代码只是 Rollout 简化版。真正实现还需要保留生成时的旧策略 Log Probability（old logprobs），供后续 Importance Sampling 和策略损失计算。

### ④ 计算 Group Advantage

这是 GRPO 的核心之一。

假设一道题生成 4 个回答：

```
rewards = [1.0, 1.0, 0.0, 0.0]
```

组内标准化：

\\[ A_i = \frac{r_i-\operatorname{mean}(r)} {\operatorname{std}(r)+\epsilon} \\]

代码：

```
import torchdef compute_group_advantages(rewards):    rewards = torch.tensor(        rewards,        dtype=torch.float32,    )    advantages = (        rewards - rewards.mean()    ) / (rewards.std(unbiased=False) + 1e-4)    return advantages
```

这样，每个回答都会得到自己的 Advantage。

这也解释了你原代码为什么要跳过所有 Advantage 都为 0 的 group：这种情况下没有组内相对优劣信号。

### ⑤ Forward / Backward

原代码：

```
fwd_bwd_future = training_client.forward_backward(    datums,    loss_fn=config.loss_fn,)
```

本地 PyTorch 实现：

```
outputs = model(    input_ids=input_ids,    attention_mask=attention_mask,)logits = outputs.logitsloss = compute_grpo_loss(    logits=logits,    old_logprobs=old_logprobs,    advantages=advantages,    response_mask=response_mask,)loss.backward()
```

其中 `compute_grpo_loss()` 是整个实现中最值得研究的部分。

以 PPO-Clip 风格的 GRPO Loss 为例：

\\[ \rho_i(\theta) = \exp\left( \log \pi\_\theta(a_i|s_i) - \log \pi\_{\mathrm{old}}(a_i|s_i) \right) \\]

\\[ \mathcal{L} = -\mathbb{E} \left[ \min\left( \rho_i A_i, \operatorname{clip}(\rho_i,1-\epsilon,1+\epsilon)A_i \right) \right] \\]

实际实现还要：

- 计算每个生成 Token 的 Log Probability。
- 只对 Response Token 计算 Loss。
- 处理 Padding Mask。
- 按照 Token 或 Sequence 维度聚合 Loss。
- 根据具体算法决定是否加入 KL Penalty。

这里不能简单把 `logits` 直接送进公式，需要先通过 `log_softmax` 和 gather 取出实际生成 Token 对应的 Log Probability。

### ⑥ Optimizer Step

原代码：

```
optim_future = training_client.optim_step(adam_params)fwd_bwd_result = fwd_bwd_future.result()optim_future.result()
```

本地实现：

```
from torch.optim import AdamWoptimizer = AdamW(    model.parameters(),    lr=config.learning_rate,    betas=(config.beta1, config.beta2),)optimizer.step()optimizer.zero_grad()
```

通常完整顺序是：

```
optimizer.zero_grad()loss.backward()optimizer.step()
```

如果使用 Gradient Accumulation，还需要控制梯度累积和更新时机。

### ⑦ 保存权重

原代码：

```
final_weights = training_client.save_weights_for_sampler(    name=run_name).result()
```

本地实现：

```
model.save_pretrained(    config.output_dir)tokenizer.save_pretrained(    config.output_dir)
```

PEFT 模式下通常保存的是 LoRA Adapter，而不是整个基础模型。

## 3. 整体训练循环对应关系

把上述步骤组合起来：

```
for step in range(effective_steps):    # 1. 获取 Batch    batch_rows = pick_batch(...)    # 2. Rollout    all_samples = []    for row in batch_rows:        samples = run_rollout_group(...)        all_samples.extend(samples)    # 3. 计算 Advantage    advantages = compute_group_advantages(...)    # 4. 构造训练数据    datums = build_grpo_datum(...)    # 5. Forward    outputs = model(...)    # 6. Compute Loss    loss = compute_grpo_loss(...)    # 7. Backward    loss.backward()    # 8. Optimizer Step    optimizer.step()    optimizer.zero_grad()    # 9. Logging    swanlab.log(...)# 10. Savemodel.save_pretrained(...)
```

这是概念上的流程，实际工程还需要处理权重同步、旧策略概率、梯度累积、显存管理等问题。

## 4. 其实最值得注意的是：训练模型和采样模型如何同步？

这是你这份 PyTRIO 代码中比较有工程含量的地方。

```
sampling_client = (    training_client.save_weights_and_get_sampling_client())
```

为什么每个 Step 都要执行？

因为 GRPO 是 On-policy（或近似 On-policy）训练：

1. 当前策略生成一组回答。
2. 根据回答计算 Reward 和 Advantage。
3. 使用这些数据更新策略参数。
4. 下一轮 Rollout 必须使用更新后的策略。

因此，训练模型更新后，采样模型也必须同步最新权重。

在本地工程中通常有两种方案：

方案 A：Colocate

适合入门

[GRPO — swift 3.9.3 documentation](https://images.openai.com/static-rsc-4/Mm8em41YQmrXfBvlW7qcXrLCiegaqEyf78BOCCXrBT3MjgI51ZQTm8zos8EY5wJGk8Q9SlzP71qaJqS6is6SqF5iOV0fCoNo7QfuJINOsL8M6a6YUZb1DlTP8ddcyZkRQhMaFYd35jJM0G7oFJRNw7h3mw_kbnsYdDXxI9cTsAo?purpose=inline)

[swift.readthedocs.io](https://swift.readthedocs.io/en/v3.9/Instruction/GRPO/GetStarted/GRPO.html?utm_source=chatgpt.com)

训练模型和 vLLM 采样引擎共用 GPU 资源，在同一进程或训练环境中运行。

优点：部署相对简单。

缺点：训练和推理争抢显存。

方案 B：Server Mode

适合规模化训练

[Brian Bartoldson (@bartoldson) on X](https://images.openai.com/static-rsc-4/9lFTDDN9Gtrc7fXa7HNfZSdwauUB3h6swwUk5peEdq3E6kHajn6oJzqkFinaujGtyCmM-R1r-qcZq47jl0grFXnAHt4GObhvskxQJ9BCefgbSTq7kb55wWE8JLzjXzpYp5JUGbV-y-KePj7UgIoED2I_XXl6DDUkX8ovASEMvMM?purpose=inline)

[x.com](https://x.com/bartoldson/status/2038373819304559058?utm_source=chatgpt.com)

Trainer 和 vLLM 分别运行在不同 GPU 上，通过通信接口请求生成，并同步模型权重。

优点：训练和推理解耦，便于扩展。

缺点：需要处理跨进程通信、权重同步和资源调度。

这两种模式都是 Hugging Face TRL 官方支持的 vLLM 集成方式。

[image](https://www.google.com/s2/favicons?domain=https://docs.vllm.ai\&sz=32)

vLLM+1



## 5. 我建议你怎么学习这份 Demo？

我不建议你直接把整套代码换成 `GRPOTrainer`，因为你目前正在学习 PostTraining 算法实现。

可以按照三个层次：

| 层次  | 实现内容                          | 目的               |
| --- | ----------------------------- | ---------------- |
| 第一层 | Transformers + PEFT + PyTorch | 理解训练过程           |
| 第二层 | vLLM + PyTorch                | 理解 Rollout 和权重同步 |
| 第三层 | 自定义 PPO / CISPO Loss          | 理解不同优化算法         |

尤其是你这份代码中的以下函数，建议自己实现：

1. `run_rollout_group()`：Rollout 和采样概率。
2. `compute_group_advantages()`：组内相对优势估计。
3. `build_grpo_datum()`：训练数据组织。
4. `compute_grpo_loss()`：PPO、Importance Sampling、CISPO。
5. `main()`：完整训练调度。

官方参考：

- [TRL GRPOTrainer](https://huggingface.co/docs/trl/grpo_trainer?utm_source=chatgpt.com)
- [vLLM + TRL 集成](https://docs.vllm.ai/en/latest/training/trl/?utm_source=chatgpt.com)
- [TRL + PEFT](https://huggingface.co/docs/trl/peft_integration?utm_source=chatgpt.com)

我的核心建议：先不要把重点放在搭建完整的分布式训练系统上。

你真正需要吃透的是：Rollout → Reward → Advantage → Log Probability → Policy Loss → Backward → Optimizer Step。

这条链路掌握以后，PyTRIO、TRL、veRL 等不同训练框架，本质上都是在不同程度上封装和优化这条训练链路。