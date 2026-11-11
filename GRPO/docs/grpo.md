

## 第二步：用当前策略采样一组回答

这里有两个细节很重要。

第一，采样用的是 `sampling_client`，不是 `training_client`。在每个 step 里，代码都会先从当前 LoRA 权重保存出一个 sampler：

```python
sampling_client = training_client.save_weights_and_get_sampling_client()
```

这一步的含义是：现在这个 sampler 就是 old policy。后面构造 loss 时用到的 `logprobs`，必须来自这个 old policy 当时采样的结果。不能等模型更新后再重算一遍糊弄过去。

第二，`num_samples=group_size` 表示同一道题一次取多个回答。拿到结果后，代码会保存三样东西：

```python
tokens = list(sequence.tokens)
logprobs = [float(value) for value in sequence.logprobs]
reward = grade_answer(text, ground_truth)
```

`tokens` 是模型生成的 completion token。

`logprobs` 是 old policy 采样时对这些 token 的 log probability。

`reward` 是我们本地打出来的分数。

这三样东西加起来，就是后面训练所需的原材料。

## 第三步：计算 group-relative advantage

同一道题的所有回答都打完分以后，才计算 advantage：

```python
mean_reward = sum(rewards) / len(rewards)
return [
    RolloutSample(
        tokens=tokens,
        logprobs=logprobs,
        text=text,
        reward=reward,
        advantage=reward - mean_reward,
    )
    for (tokens, logprobs, text), reward in zip(raw_samples, rewards, strict=True)
]
```

举个例子，假设某道题采样 4 个回答，reward 是：

```text
[1, 0, 1, 0]
```

组内平均分是 `0.5`，那么 advantage 就是：

```text
[+0.5, -0.5, +0.5, -0.5]
```

这就是 GRPO 的核心味道：不是“答对就加分”这么粗，而是“在同一道题的这一组回答里，你比平均水平好还是差”。

如果某一组 reward 全都一样，比如：

```text
[0, 0, 0, 0]
```

或者：

```text
[1, 1, 1, 1]
```

那么所有 advantage 都是 0，这一组没有训练信号。代码里会直接跳过：

```python
if all(sample.advantage == 0.0 for sample in rollout_samples):
    n_degenerate += 1
    continue
```

这也是我建议记录 `frac_degenerate` 的原因。它越高，说明这个 batch 里真正能给 GRPO 提供相对优劣信号的题越少。模型太弱时经常全错，模型太强时也可能全对，这两种情况对 GRPO 都不太友好。

## 第四步：把 rollout 转成 PyTRIO Datum

PyTRIO 的内置 `importance_sampling` 和 `ppo` loss 需要三类输入：

```text
target_tokens
logprobs
advantages
```

它们都要和 `model_input` 严格等长。

代码在 `build_grpo_datum` 里做这件事：

```python
def build_grpo_datum(prompt_tokens: list[int], sample: RolloutSample) -> trio.Datum:
    if not sample.tokens:
        raise ValueError("Cannot train on an empty completion")

    observation_len = len(prompt_tokens) - 1
    input_tokens = prompt_tokens + sample.tokens[:-1]
    target_tokens = [0] * observation_len + sample.tokens
    padded_logprobs = [0.0] * observation_len + sample.logprobs
    padded_advantages = [0.0] * observation_len + [sample.advantage] * len(sample.tokens)

    return trio.Datum(
        model_input=trio.ModelInput.from_ints(input_tokens),
        loss_fn_inputs={
            "target_tokens": np.asarray(target_tokens, dtype=np.int64),
            "logprobs": np.asarray(padded_logprobs, dtype=np.float32),
            "advantages": np.asarray(padded_advantages, dtype=np.float32),
        },
    )
```

这里最容易写错的是右移对齐。

语言模型训练永远是：用前面的 token 预测下一个 token。所以：

```text
model_input = prompt + completion[:-1]
target      =          completion
```

那 prompt 部分怎么办？prompt 是上下文，不是我们要强化学习的对象。代码用 0 占位：

```python
target_tokens = [0] * observation_len + sample.tokens
padded_logprobs = [0.0] * observation_len + sample.logprobs
padded_advantages = [0.0] * observation_len + [sample.advantage] * len(sample.tokens)
```

也就是说，只有 completion token 的 advantage 非零，prompt token 不参与训练。

换句话说，prompt 只是上下文，模型学的是：看到这个 prompt 后，下次更倾向于走向更高 reward 的 completion。

## 第五步：提交 forward/backward 和 optimizer step

收集完一个 batch 的 datums 后，训练部分其实很短：

```python
if config.loss_fn in BUILTIN_LOSS_FNS:
    fwd_bwd_future = training_client.forward_backward(
        datums,
        loss_fn=config.loss_fn,
    )
```

`BUILTIN_LOSS_FNS` 是：

```python
BUILTIN_LOSS_FNS = {"importance_sampling", "ppo"}
```

也就是说，`importance_sampling` 和 `ppo` 都能直接复用同一批 GRPO datum。区别不在 rollout，而在 loss 如何处理 `logprobs` 和 `advantages`。

然后做优化器更新：

```python
optim_future = training_client.optim_step(adam_params)
fwd_bwd_result = fwd_bwd_future.result()
optim_future.result()
loss_metrics = dict(fwd_bwd_result.metrics)
```

本地代码只是把训练任务提交给 PyTRIO。真正的模型前向、反向传播、LoRA 参数更新，都在远端完成。对我来说，这就是 PyTRIO 很适合写这类复现实验的原因：我可以把注意力放在算法变量上，比如 reward、advantage、loss、group size，而不是一直处理训练基础设施。

## 三个 loss 分别在优化什么？

这份 demo 的一个重点，是同一套 GRPO rollout 可以切换三个 loss：

```bash
--loss-fn importance_sampling
--loss-fn ppo
--loss-fn cispo
```

它们吃的数据是一样的：

```text
target_tokens: 模型实际生成的 token
logprobs:      old policy 采样这些 token 时的 logprob
advantages:    这条 completion 的组内相对好坏
```

区别在于怎么把这些东西变成梯度。

### 1. importance_sampling：最直接地推高好 token，压低坏 token

Importance Sampling 的直觉是：

```text
ratio = exp(current_logprob - old_logprob)
objective = ratio * advantage
```

如果 advantage 是正的，说明这条 completion 比同组平均更好。那就提高当前模型生成这些 token 的概率。

如果 advantage 是负的，说明这条 completion 比同组平均更差。那就降低当前模型生成这些 token 的概率。

这里的 `ratio` 用来修正“数据是 old policy 采样出来的，但我们正在训练 current policy”这件事。old policy 和 current policy 差得越多，ratio 就越偏离 1。

它的优点是直接，坏处也直接：没有 clip，策略可能更新得比较猛。小实验里这很方便，因为我们能清楚看到 reward 信号怎么进到 loss；正式训练时通常要更小心。

### 2. ppo：目标还是一样，但给策略更新加限速

PPO 仍然在做这件事：

```text
让高 advantage token 概率上去，让低 advantage token 概率下来
```

但它会对 ratio 做 clip。直觉上，如果 current policy 已经比 old policy 更喜欢某个 token 很多，就不要继续按原来的力度猛推。

可以把 PPO 想成带限速的 importance sampling：

```text
unclipped = ratio * advantage
clipped   = clip(ratio, 1 - eps, 1 + eps) * advantage
objective = min(unclipped, clipped)
```

所以 PPO 优化的目标是：在不让当前策略离 old policy 太远的前提下，最大化 advantage 加权后的生成概率。

这也是为什么很多 RLHF / RLVR 系统会偏向 PPO 或 PPO 变体。它不是最简单的，但稳定性通常更好。

### 3. cispo：把 clipped ratio 当固定权重，真正优化 logprob

`cispo` 在这份 demo 里不是 PyTRIO 内置 loss，而是用 custom loss 写出来的。代码里的核心公式是：

```python
prob_ratio = torch.exp(target_logprobs - sampling_logprobs)
clipped_ratio = torch.clamp(
    prob_ratio,
    min=clip_low_threshold,
    max=clip_high_threshold,
)
cispo_objective = clipped_ratio.detach() * target_logprobs * advantages
loss = -cispo_objective.sum()
```

它和 PPO 的关键区别在 `.detach()`。

`clipped_ratio.detach()` 的意思是：ratio 可以影响这一项 loss 的权重，但它本身不再参与梯度回传。真正被优化的是 `target_logprobs`。

所以我会这样理解 CISPO：

```text
PPO:   clip objective，让目标本身更保守。
CISPO: clip ratio，把它当成固定砝码，控制每个 token 的学习力度。
```

这三者放在一起看：

| loss | 优化目标 | 稳定性手段 | 适合用来观察什么 |
| --- | --- | --- | --- |
| `importance_sampling` | 直接最大化 `ratio * advantage` | 没有明显限速 | reward 信号最直接怎么推动 token 概率 |
| `ppo` | 最大化 clipped surrogate objective | clip ratio 对策略更新限速 | 同样 reward 下，保守更新是否更稳 |
| `cispo` | 最大化 `detach(clipped_ratio) * logprob * advantage` | ratio clip 后只当固定权重 | custom loss 如何控制梯度形态 |

注意，这里比较的是 loss 目标，不是说某个一定更强。GRPO 这类实验非常吃 reward、数据难度、group size、采样温度、学习率和训练步数。变量这么多，正好用 PyTRIO 开几组并行跑，不用一组一组干等。

## 如何用 PyTRIO 实现自定义 loss？

这一节是我觉得最有意思的地方。

如果只跑内置 `importance_sampling` 或 `ppo`，我们直接把 datums 交给：

```python
training_client.forward_backward(datums, loss_fn=config.loss_fn)
```

但 `cispo` 不走内置 loss，而是走：

```python
training_client.forward_backward_custom(custom_datums, loss_fn)
```

PyTRIO custom loss 的分工是：

1. 远端模型负责 forward，算出当前模型对 `target_tokens` 的逐 token logprob。
2. 本地 Python 的 `loss_fn` 接收这些可求导 logprob。
3. 你用 torch 写任意 loss，返回 `(loss, metrics)`。
4. PyTRIO 根据这个 loss 做 backward 和参数更新。

也就是说，你不是在本地训练模型；你只是在本地定义“这些 logprob 应该怎么变成 loss”。

### 先把 Datum 变成 custom forward 需要的形态

内置 `importance_sampling` datum 里有：

```text
target_tokens
logprobs
advantages
```

但 custom forward 只需要模型重新计算当前策略的 `target_tokens` logprob，所以代码先做一次转换：

```python
def build_custom_forward_datum(datum: trio.Datum) -> trio.Datum:
    return trio.Datum(
        model_input=datum.model_input,
        loss_fn_inputs={
            "target_tokens": datum.loss_fn_inputs["target_tokens"],
        },
    )
```

old policy 的 logprobs 和 advantage 不能丢。它们会通过闭包传进 custom loss：

```python
sampling_logprobs_list = [
    get_float_tensor_values(datum, "logprobs") for datum in datums
]
advantages_list = [
    get_float_tensor_values(datum, "advantages") for datum in datums
]
```

### 再写 loss_fn

`make_cispo_loss_fn` 会返回一个真正交给 PyTRIO 的 `cispo_loss_fn`：

```python
def make_cispo_loss_fn(
    sampling_logprobs_list: list[list[float]],
    advantages_list: list[list[float]],
    clip_low_threshold: float,
    clip_high_threshold: float,
):
    def cispo_loss_fn(data, logprobs_list):
        datum_losses = []

        for target_logprobs, sampling_values, advantage_values in zip(
            logprobs_list,
            sampling_logprobs_list,
            advantages_list,
            strict=True,
        ):
            target_logprobs = target_logprobs.float()
            device = target_logprobs.device
            sampling_logprobs = torch.as_tensor(
                sampling_values,
                dtype=torch.float32,
                device=device,
            )
            advantages = torch.as_tensor(
                advantage_values,
                dtype=torch.float32,
                device=device,
            )

            prob_ratio = torch.exp(target_logprobs - sampling_logprobs)
            clipped_ratio = torch.clamp(
                prob_ratio,
                min=clip_low_threshold,
                max=clip_high_threshold,
            )
            cispo_objective = clipped_ratio.detach() * target_logprobs * advantages
            datum_losses.append(-cispo_objective.sum())

        loss = torch.stack(datum_losses).sum()
        return loss, {"loss_mean": float(loss.detach().item())}

    return cispo_loss_fn
```

真实代码里还多记了一些 metrics，比如：

```text
cispo/train_tokens
cispo/ratio_mean
cispo/clipped_ratio_mean
cispo/clip_fraction
```

这些指标很有用。比如 `clip_fraction` 高，说明很多 token 的 ratio 被 clip 了；这时你就要看学习率是不是太大、采样策略是不是和当前策略偏离太远。

最后提交：

```python
custom_datums = [build_custom_forward_datum(datum) for datum in datums]
fwd_bwd_future = training_client.forward_backward_custom(
    custom_datums,
    make_cispo_loss_fn(
        sampling_logprobs_list=sampling_logprobs_list,
        advantages_list=advantages_list,
        clip_low_threshold=config.cispo_clip_low_threshold,
        clip_high_threshold=config.cispo_clip_high_threshold,
    ),
)
```

学会这套写法，后面复现 DAPO、GSPO、Dr.GRPO，或者自己试一个新的 token-level weighting，都是同一条路：

```text
保留 rollout / reward / advantage 管线
替换 custom loss
用 SwanLab 对比实验
```

## 记录哪些指标？

代码里 SwanLab 记录的指标不多，但够用：

```python
log_payload = {
    "reward": mean_reward,
    "frac_degenerate": frac_degenerate,
    "rollout/avg_gen_len": avg_gen_len,
    "datums": len(datums),
    "train_tokens": train_tokens,
    ...
}
```

重点看这几个：

| 指标 | 含义 |
| --- | --- |
| `reward` | 当前 batch 每道题 group 平均 reward 的均值 |
| `frac_degenerate` | reward 全相同、没有训练信号的 group 比例 |
| `rollout/avg_gen_len` | 平均生成长度 |
| `datums` | 真正进入训练的 completion 数 |
| `train_tokens` | 非零 advantage token 数 |
| `loss_mean` | trainer 返回的平均 loss |
| `cispo/clip_fraction` | CISPO 中 ratio 被 clip 的比例 |

只看 reward 不够。比如 reward 没变，可能是训练没起效；也可能是 `frac_degenerate` 太高，压根没有多少有效样本；也可能是模型开始生成更长推理，短期 reward 还没体现出来。

## 怎么比较三个 loss？

最简单的方式，是其他参数固定，只换 `--loss-fn`。

```bash
uv run python experiments/grpo/01-demo-sync.py \
  --steps 30 \
  --batch-size 4 \
  --group-size 8 \
  --max-tokens 512 \
  --loss-fn importance_sampling \
  --swanlab-mode online

uv run python experiments/grpo/01-demo-sync.py \
  --steps 30 \
  --batch-size 4 \
  --group-size 8 \
  --max-tokens 512 \
  --loss-fn ppo \
  --swanlab-mode online

uv run python experiments/grpo/01-demo-sync.py \
  --steps 30 \
  --batch-size 4 \
  --group-size 8 \
  --max-tokens 512 \
  --loss-fn cispo \
  --swanlab-mode online
```

如果要更严谨，可以再加几组参数：

```text
group_size: 4 / 8
learning_rate: 1e-5 / 4e-5 / 8e-5
temperature: 0.7 / 1.0
cispo_clip_high_threshold: 2.0 / 4.0
```

这正是我前面说的 PyTRIO 优势。单跑一个 GRPO demo，任何框架都可以。真正麻烦的是：我要同时评估 3 个 loss、10 组参数，还想把记录、权重、运行日志都留好。PyTRIO 把底层训练资源托管掉以后，本地实验就变成普通 Python 任务。你可以把不同配置开成多个进程，或者写一个简单的 launcher 批量跑，重点看 SwanLab 结果。

当然，这不代表资源是免费的。采样和训练仍然消耗远端算力。它的价值是你不需要自己维护 8 卡训练服务，也不用在每次改 loss 时重新处理训推一体、权重同步和 checkpoint 管理。

## 这份 demo 和论文版 GRPO 有哪些差异？

为了让第一篇足够清楚，我保留了几个简化。

第一，reward 是 rule-based 0/1 reward。DeepSeekMath 论文里还讨论 reward model、outcome supervision、process supervision 等设置。本文先从可验证 reward 入手，因为它最容易复现，也最适合数学题。

第二，advantage 只用了：

```text
reward - mean_reward
```

论文里会做组内标准化。后续如果要更贴近论文，可以改成：

```python
std_reward = np.std(rewards)
advantage = (reward - mean_reward) / (std_reward + 1e-8)
```

第三，这份代码没有显式加 reference KL。我们这里的重点是把 GRPO 的 rollout、advantage、loss 和 PyTRIO 训练链路讲清楚。要做更完整的论文复现，可以在 reward 或 custom loss 里加入 reference policy 的约束。

这些简化不影响第一篇的核心目的：把 GRPO 的训练逻辑跑通，并且把 loss 这个变量单独拎出来比较。

## 小结

GRPO 的关键不是“神秘的新 RL 算法”，而是一个很朴素的替换：

```text
PPO:  用 value model 估 baseline
GRPO: 用同一 prompt 下多个回答的组内平均分估 baseline
```

这让它特别适合数学题、代码题、工具调用这类可验证任务。只要你能写 reward，就可以先对同一个 prompt 采样一组回答，在组内算相对 advantage，然后用 policy gradient 类 loss 更新模型。

这篇文章对应的 PyTRIO 代码做了三件事：

1. 用 GSM8K + boxed answer reward 跑一个最小 GRPO。
2. 用同一套 rollout 数据比较 `importance_sampling`、`ppo`、`cispo`。
3. 用 `forward_backward_custom` 演示如何在 PyTRIO 里写自己的 loss。

下一篇 OPD 会把 reward 换成 teacher 信号。到时候我们不再问“这个答案答对了吗”，而是问“student 走出来的这条轨迹，teacher 是否更认可”。这会更接近蒸馏，也更适合没有标准答案但有强 teacher 的任务。
