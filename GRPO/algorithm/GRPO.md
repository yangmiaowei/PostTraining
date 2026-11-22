# GRPO

Group Relative Policy Optimization 组内相关策略优化算法

[TOC]

为什么要提出 GRPO？一句话：PPO 好用，但太重。

PPO 是 actor-critic 方法。除了 policy model，还要训练一个 value model 来估计 baseline。对于 LLM 来说，这个 value model 往往也是一个很大的模型，显存和计算都会上去。而且数学题这类任务经常只有最后答案能打分，想让 value model 给每个 token 都估得很准，也不是一件自然的事。



GRPO 不规定 reward 必须怎么写。它只关心一件事：给同一个 prompt 的多个回答打分，然后在组内比较。GRPO 的采样不是“每道题只生成一个答案”。它必须对同一个 prompt 采样多个 completion。因为 advantage 是组内相对值，只有一个回答就没法比较。



GRPO 的思路很直接：

1. 对同一个问题，采样一组回答。
2. 给每个回答打 reward。
3. 不再额外训练 value model，而是用这一组回答的平均 reward 当 baseline。
4. 比组内平均分高的回答，advantage 为正；低的为负。
5. 用这个 advantage 去更新 policy。

![grpo-flow-xiaohei](GRPO/grpo-flow-xiaohei.png)

用公式写就是：

$$
A_i = r_i - \mathrm{mean}(r_1, r_2, \ldots, r_G)
$$

论文里通常还会除以组内标准差，做标准化：

$$
A_i = \frac{r_i - \mathrm{mean}(r_1, r_2, \ldots, r_G)}{\mathrm{std}(r_1, r_2, \ldots, r_G)}
$$

这份 demo 为了保持逻辑清楚，只用了 `reward - mean_reward`。对于 GSM8K 这种 0/1 reward 的小实验，这已经足够把 GRPO 的核心跑起来：同一道题里，相对更好的答案被鼓励，相对更差的答案被压低。



![image-20260910163430207](GRPO/image-20260910163430207.png)

- 与PPO相比，==无需额外训练价值模型，通过从同一问题的多个输出中计算平均奖励来替代价值函数的作用==，从而减少了显存和计算负担，但依赖于奖励模型的评分来区分输出的好坏，这对于奖励模型的设计也提出了更高的要求。





## 1

假设我们训练一个模型，让它回答：

问题：1+1 等于多少？

我们让模型针对同一个问题生成 4 个回答：

| Completion | 回答 | Reward |
| ---------- | ---- | ------ |
| A          | 2    | 1.0    |
| B          | 3    | 0.0    |
| C          | 2    | 1.0    |
| D          | 4    | 0.0    |

GRPO 想做的事情非常直观：

- A、C：表现好，增加它们被生成的概率。
- B、D：表现差，降低它们被生成的概率。

但是这里有一个问题：

增加多少？降低多少？

这就引出了 Advantage。



## 2

GRPO 的核心逻辑其实只有四步

Step 1 · Rollout

生成多个回答

同一个 Prompt，采样生成一组 Completion。



Step 2 · Reward

计算奖励

用 Reward Model 或规则程序评价每个回答。



Step 3 · Advantage

计算相对优势

比较每个回答在这一组中的表现，得到 Advantage。



Step 4 · Policy Optimization

更新模型参数

利用 Importance Sampling 和 Clipping 等机制，优化模型生成策略。



你先记住：GRPO 的本质是让模型通过组内比较，学习哪些回答方式更值得被生成。



## 3

| 概念                | 它解决的问题                       |
| ------------------- | ---------------------------------- |
| Rollout             | 从哪里获得训练样本？               |
| Reward              | 怎样评价回答好坏？                 |
| Advantage           | 这个回答比组内平均水平好多少？     |
| Log Probability     | 模型生成这个回答的概率有多大？     |
| Importance Sampling | 如何修正新旧策略之间的概率差异？   |
| Clipping            | 如何限制策略更新幅度？             |
| KL Divergence       | 如何约束模型不要偏离参考模型太远？ |

尤其要注意：

Reward 不等于 Advantage，Log Probability 也不等于 Probability。

它们分别承担不同的职责。



## Advantage：为什么有了 Reward，还需要 Advantage？

假设同一个问题生成了 4 个回答：

| 回答 | Reward |
| ---- | ------ |
| A    | 10     |
| B    | 8      |
| C    | 6      |
| D    | 4      |

Reward 告诉我们每个回答的绝对得分。

但是 GRPO 更关心的是：

这个回答在同一组回答中表现得怎么样？

先计算组内平均奖励：
$$
\bar R = \frac{10+8+6+4}{4}=7
$$
再计算每个回答与平均值的差距：
$$
A_i=R_i-\bar R
$$

| 回答 | Reward | Advantage |
| ---- | ------ | --------- |
| A    | 10     | +3        |
| B    | 8      | +1        |
| C    | 6      | -1        |
| D    | 4      | -3        |

这就是最简单的组内 Advantage。

实际 GRPO 通常还会除以组内标准差，进行标准化：
$$
A_i=\frac{R_i-\operatorname{mean}(R)} {\operatorname{std}(R)}
$$


为什么这样做？

因为 Reward 只告诉模型得了多少分，而 Advantage 告诉模型相对于同组其他回答，应该鼓励还是抑制。

- Advantage > 0：鼓励这种回答。
- Advantage < 0：抑制这种回答。
- Advantage = 0：没有相对优势。

这里有一个关键认识：

Advantage 是用来指导策略更新的信号，不是另一种 Reward。



## Log Probability：为什么训练模型需要计算回答的对数概率？

先从一个最简单的问题开始。

假设模型回答：

> 今天天气很好

模型实际上是逐 Token 生成的。

假设生成概率如下：

| Token | 条件概率 |
| ----- | -------- |
| 今天  | 0.5      |
| 天气  | 0.4      |
| 很    | 0.6      |
| 好    | 0.8      |

那么整个回答的概率就是：
$$
P(y|x)=0.5\times0.4\times0.6\times0.8
$$

$$
P(y|x)=0.09
$$

这就是模型生成整个回答的概率。

但有一个问题：概率连乘不方便计算，而且数值容易非常小。

所以我们取对数：
$$
\log P(y|x)
$$
利用对数性质：
$$
\log P(y|x) = \log 0.5+\log 0.4+\log 0.6+\log 0.8
$$
原本的乘法就变成了加法。

这就是 Log Probability。

### 为什么 GRPO 需要它？

因为我们需要知道：

当前模型有多倾向于生成这个回答？

例如：

- 旧模型生成回答 A 的概率是 0.1。
- 新模型生成回答 A 的概率是 0.2。

说明新模型更倾向于生成 A。

GRPO 就需要利用这种概率变化，结合 Advantage 判断策略更新是否符合预期。

这里就会引出下一个概念：Importance Sampling。





- Reward：回答本身获得的奖励。
- Advantage：回答相对于组内其他回答的表现。

下一层需要理解的是：为什么 Advantage 为正，就应该增加这个回答的生成概率？

这涉及策略梯度（Policy Gradient）。



还需要进一步区分：

- Log Probability：模型对某个 Token 或序列的概率取对数。
- Probability Ratio：新策略与旧策略对同一个回答赋予的概率之比。

后者才是 GRPO 目标函数中的重要组成部分。





## Advantage 是如何真正影响模型参数的？

这里需要建立一个非常重要的联系：

> Advantage 决定优化方向，Log Probability 提供优化对象，梯度下降真正改变模型参数。

### 1. 先理解：提高一个回答的生成概率意味着什么？

假设模型回答一个问题时，生成了：

> 今天天气很好

模型逐 Token 生成这个回答。

假设我们希望模型以后更倾向于生成这个回答，那么就需要：
$$
P_\theta(y|x)\uparrow
$$
其中：

- $x$：Prompt
- $y$：Completion
- $\theta$：模型参数

但是我们不能直接对概率做一个简单的加法，让它变大。

我们需要构造一个可以通过梯度下降优化的目标函数。



### 2. Advantage 如何进入目标函数？

先看一个简化版的 Policy Gradient 目标：
$$
J(\theta)=A\log P_\theta(y|x)
$$
这里假设 Advantage 是一个固定值。

我们分两种情况。

情况 A：Advantage 为正
$$
A=+2
$$
那么：
$$
 J(\theta)=2\log P_\theta(y|x) 
$$
我们希望最大化这个目标。

由于对数函数单调递增：
$$
P_\theta(y|x)\uparrow
$$
也就是说，模型会提高这个回答的生成概率。

情况 B：Advantage 为负
$$
A=-2
$$
那么：
$$
J(\theta)=-2\log P_\theta(y|x)
$$
最大化这个目标，就意味着降低这个回答的生成概率。



Advantage 决定更新方向

A > 0

鼓励

提高回答生成概率



A < 0

抑制

降低回答生成概率

注意：这里的 \(J\) 是要最大化的目标。如果代码使用的是 Loss，通常会取负号，交给梯度下降最小化。





## 3. 为什么使用 Log Probability？

现在你应该能理解它的作用了。

我们要优化的是：
$$
J(\theta)=A\log P_\theta(y|x)
$$
对模型参数求梯度：
$$
\nabla_\theta J(\theta) = A\nabla_\theta\log P_\theta(y|x)
$$
这条公式非常重要。

它说明：

- $A$ 决定梯度的方向和缩放程度。
- $\nabla_\theta\log P_\theta(y|x)$ 描述模型参数如何影响这个回答的生成概率。

所以，Log Probability 不只是为了方便计算，它还是策略梯度推导中的核心数学形式。



## 4. 回到 GRPO：为什么它还需要 Probability Ratio？

刚才我们讲的是简化的 Policy Gradient。

但是实际 GRPO 中，生成回答的模型和当前正在更新的模型可能不是同一个策略。

例如：

- 采样时使用旧策略 $\pi_{\text{old}}$。
- 更新时使用新策略 $\pi_\theta$。

因此需要比较：
$$
r(\theta)= \frac{\pi_\theta(y|x)} {\pi_{\text{old}}(y|x)}
$$
这就是 Probability Ratio（概率比率）。

举例：

| 项目              | 概率 |
| ----------------- | ---- |
| 旧策略            | 0.1  |
| 新策略            | 0.2  |
| Probability Ratio | 2.0  |

说明新策略生成这个回答的概率变成了旧策略的 2 倍。

实际 GRPO 是逐 Token 计算这个比率，而不是简单地只计算整个序列的概率比率。





我明白了reward和advantage的关系，policy gradient和loss的联系，还有advantage怎么通过loss指导policy gradient。probability ratio还不太明白。





GRPO 最重要的一条主线：
$$
Reward\rightarrow Advantage\rightarrow Loss \rightarrow Policy\ Gradient\rightarrow\theta
$$

## 为什么已经有了 Log Probability，还需要 Probability Ratio？

### 1. 问题的来源：生成数据的模型和训练模型可能不同

假设我们有一个模型，叫 Policy Old。

它负责生成训练数据（Rollout）。

例如：

Prompt：1+1 等于多少？

Policy Old 生成了回答：

> 2

这个回答的生成概率是：
$$
P_{\text{old}}(y|x)=0.1
$$
现在我们拿着这个回答训练模型。

经过一次参数更新，模型变成了 Policy New。

此时，它对同一个回答的生成概率可能变成：
$$
P_{\text{new}}(y|x)=0.2
$$
注意：这里的 Prompt 和 Completion 都没有变化，变化的是模型参数。

于是我们可以计算：
$$
r(\theta)= \frac{P_{\text{new}}(y|x)} {P_{\text{old}}(y|x)} =\frac{0.2}{0.1}=2
$$
这个 2 就是 Probability Ratio。

### 2. Probability Ratio 究竟表达什么？

它表达的是：

当前策略相对于采样时的旧策略，对这个回答的==生成倾向==改变了多少。

Probability Ratio 的含义

0.5 降低到一半

1.0 没有变化

2.0 提高到两倍

| Ratio | 含义                        |
| ----- | --------------------------- |
| 0.5   | 新策略概率是旧策略的一半    |
| 1.0   | 新旧策略概率相同            |
| 1.5   | 新策略概率是旧策略的 1.5 倍 |
| 2.0   | 新策略概率是旧策略的 2 倍   |

注意，Ratio 比较的是概率的相对变化，不是概率本身。

例如：

- 0.1 → 0.2，Ratio = 2
- 0.4 → 0.8，Ratio = 2

两种情况的绝对概率变化不同，但==相对变化==相同。



### 3. 为什么不能直接使用新策略的 Log Probability？

这里涉及一个重要问题：训练数据是由旧策略生成的。

假设旧策略生成了一个回答，我们计算了它的 Reward 和 Advantage。

但在训练过程中，新策略不断更新。

如果不考虑==新旧策略的差异==，就无法正确处理：

- 样本是从哪个策略分布中采样的？
- 当前策略对这些样本的概率发生了什么变化？
- 应该如何利用旧策略生成的样本更新当前策略？

Probability Ratio 正是 PPO / GRPO 中用于衡量新旧策略差异的重要工具。

从强化学习的角度看，它也与 Importance Sampling（重要性采样）密切相关。





### 4. 进入 GRPO Loss

现在把刚才理解的 Advantage 和 Probability Ratio 放在一起：
$$
J(\theta)=r(\theta)A
$$
假设：
$$
A=2,\quad r(\theta)=1.5
$$
那么：
$$
J(\theta)=1.5\times2=3
$$
这意味着：这个回答有正向优势，而且当前策略已经提高了它的生成概率。

如果：
$$
A=-2,\quad r(\theta)=1.5
$$
那么：
$$
J(\theta)=-3
$$
说明这个回答表现不好，但当前策略反而提高了它的生成概率。

这就是 Advantage 和 Probability Ratio 协同工作的地方。

不过，这还不是完整的 GRPO Loss。接下来还需要 Clipping，防止策略更新过度。





## 解释importance sampling。probablity ratio是在loss里用到，就是说loss实际用的是probablity ratio而不是logprob？这些概念分别用在哪里



GRPO 的 Loss 里面确实主要使用 Probability Ratio，而不是直接把 Log Probability 当作优化项。但 Log Probability 仍然是计算 Probability Ratio 的基础。

这几个概念不是相互替代的，而是处于不同的计算层次。

我们把它们放在一条计算链上看。

### 一、先理解 Importance Sampling（重要性采样）

Importance Sampling 是一种统计估计方法。

它要解决的问题是：

如果我们想估计一个分布下的期望，但是手里只有从另一个分布采样的数据，该怎么办？

举个例子。

假设：

- 旧策略 \(P\)：负责生成训练数据。
- 新策略 \(Q\)：我们真正想评估的策略。

我们希望计算新策略下某个函数 \(f(x)\) 的期望：
$$
\mathbb E_{x\sim Q}[f(x)]
$$
但我们手里的样本是从旧策略 \(P\) 采样的。

怎么办？

利用概率分布之间的关系：
$$
\mathbb E_{x\sim Q}[f(x)] = \mathbb E_{x\sim P} \left[ \frac{Q(x)}{P(x)}f(x) \right]
$$
其中：
$$
\underbrace{\frac{Q(x)}{P(x)}}_{\text{Importance Weight}}
$$
就是重要性权重。

它的作用是：修正样本的权重，让从旧分布采样的数据能够用于估计新分布下的期望。

#### 1. 一个直观例子

假设旧策略生成了两个回答：

| 回答 | 旧策略概率 | 新策略概率 |
| ---- | ---------- | ---------- |
| A    | 0.2        | 0.4        |
| B    | 0.8        | 0.6        |

计算重要性权重：

| 回答 | Probability Ratio |
| ---- | ----------------- |
| A    | 0.4 / 0.2 = 2     |
| B    | 0.6 / 0.8 = 0.75  |

这意味着：

- A 在新策略中更常见，权重提高。
- B 在新策略中不那么常见，权重降低。

这就是 Importance Sampling 的直觉。

注意：重要性权重不一定代表模型参数更新方向，它首先是一种分布修正权重。

### 二、Probability Ratio 和 Log Probability 是什么关系？

先看语言模型生成一句话的过程。

假设：

Prompt：1+1 等于多少？

Completion：2

模型生成这个 Completion 时，会计算：
$$
P_\theta(y|x)
$$
如果按 Token 展开：
$$
P_\theta(y|x) = \prod_{t=1}^{T} P_\theta(y_t|x,y_{<t})
$$
为了方便计算，我们取对数：
$$
\log P_\theta(y|x) = \sum_{t=1}^{T} \log P_\theta(y_t|x,y_{<t})
$$
这就是 Log Probability。

现在分别计算新旧策略的 Log Probability：
$$
\log P_{\text{new}}(y|x)
$$

$$
\log P_{\text{old}}(y|x)
$$

根据对数性质：
$$
\begin{aligned} r(\theta) &=\frac{P_{\text{new}}(y|x)} {P_{\text{old}}(y|x)}=\exp\left( \log P_{\text{new}}(y|x) -\log P_{\text{old}}(y|x) \right) \end{aligned}
$$


所以：

Probability Ratio 是通过新旧策略的 Log Probability 计算出来的。

它们不是两个互不相关的东西。



### 三、这些概念分别用在哪里？

这是你最关心的部分。我们把 GRPO 的计算过程拆成几个阶段。

#### GRPO 核心计算链

\1. Rollout

旧策略生成 Completion，得到训练样本。



\2. Reward & Advantage

评价回答，计算组内优势 \(A\)。



\3. Log Probability

分别计算当前策略和旧策略对采样 Token 的 Log Probability。

提供计算概率比率所需的数据



\4. Probability Ratio
$$
r_t(\theta)= \exp(\log p_\theta-\log p_{\rm old})
$$
衡量当前策略相对于采样策略的概率变化



\5. GRPO Loss

将 Ratio、Advantage、Clipping 等组合起来，构造优化目标。



\6. Backpropagation & Optimizer

通过梯度反向传播，更新模型参数。





## 四、GRPO 中真正使用的 Loss 是什么？

现在看核心公式：
$$
\mathcal L_{\text{PPO-clip}} = -\mathbb E_t \left[ \min \begin{pmatrix} r_t(\theta)A_t,\\ \operatorname{clip}(r_t(\theta),1-\epsilon,1+\epsilon)A_t \end{pmatrix} \right]
$$
这里先不管 KL 项。

你可以看到：

- $r_t(\theta)$：Probability Ratio
- $A_t$：Advantage
- $\epsilon$：Clipping 的限制范围
- 负号：因为优化器通常执行 Loss 最小化，而不是目标最大化。

这里的 Ratio 是逐 Token 计算的：
$$
r_t(\theta)= \frac{ \pi_\theta(y_t|x,y_{<t}) }{ \pi_{\rm old}(y_t|x,y_{<t}) }
$$
这点非常重要：前面我们用整段回答的概率举例，是为了理解原理；实际常见的 PPO/GRPO 实现通常使用逐 Token 的概率比率。

另外，GRPO 还会对同一回答的 Token 级目标进行聚合，并根据具体实现处理序列长度和掩码。

## 五、Log Probability 不直接出现在公式里，就不重要了吗？

恰恰相反。

虽然 Loss 显式使用的是 Ratio，但计算 Ratio 时需要 Log Probability，而且反向传播也会经过 Log Probability。

因为：
$$
r_t(\theta)= \exp\left( \log p_\theta-\log p_{\rm old} \right)
$$
对当前模型参数求导：
$$
\nabla_\theta r_t(\theta) = r_t(\theta)\nabla_\theta \log p_\theta
$$
你看，Log Probability 又出现了。

所以这几个概念的关系是：

- Log Probability：计算模型对 Token 的生成概率，方便求导。
- Probability Ratio：比较当前策略与旧策略的概率变化。
- Importance Sampling：Ratio 背后的统计学原理，用于分布修正。
- GRPO Loss：利用 Ratio 和 Advantage 构造策略优化目标。
- Policy Gradient：对目标求梯度，指导模型参数更新。

| 概念                | 所属领域 | 在 GRPO 中的作用                   |
| ------------------- | -------- | ---------------------------------- |
| Reward              | 奖励评价 | 评价回答质量                       |
| Advantage           | 策略优化 | 指示回答的相对优势                 |
| Log Probability     | 概率计算 | 计算 Token 概率及其梯度            |
| Probability Ratio   | 概率比率 | 衡量新旧策略概率变化               |
| Importance Sampling | 统计估计 | 解释如何用旧分布样本估计新分布期望 |
| Clipping            | 策略优化 | 限制策略更新幅度                   |
| Policy Gradient     | 强化学习 | 计算策略参数梯度                   |



```
# 1. 计算当前策略的 log probability
new_log_probs = model_log_probs(
    model, prompt, completion
)

# 2. 计算旧策略的 log probability
old_log_probs = model_log_probs(
    old_model, prompt, completion
)

# 3. 计算 Probability Ratio
ratio = torch.exp(
    new_log_probs - old_log_probs
)

# 4. 计算 GRPO Loss
loss1 = ratio * advantages

loss2 = torch.clamp(
    ratio,
    1 - epsilon,
    1 + epsilon
) * advantages

loss = -torch.minimum(loss1, loss2).mean()

# 5. 反向传播
loss.backward()

# 6. 更新参数
optimizer.step()
```





GRPO 的策略优化目标，核心是 Probability Ratio 和 Advantage 的组合。

GRPO Loss : $\boxed{r_t(\theta)\cdot A_t}$

它们各自承担不同职责：

- Probability Ratio：当前策略相对于旧策略，改变了多少。
- Advantage：这个回答应该被鼓励还是抑制，以及鼓励或抑制的程度。



把 GRPO 的核心逻辑总结成：
$$
\boxed{ Reward\rightarrow Advantage }
$$

$$
\boxed{ LogProb\rightarrow Ratio }
$$

$$
\boxed{ Ratio\times Advantage \rightarrow GRPO\ Loss \rightarrow Gradient \rightarrow Parameter\ Update }
$$



## Clipping：为什么要限制策略更新幅度？

Clipping：限制新旧策略的变化幅度

先回顾 Probability Ratio：
$$
r_t(\theta)= \frac{\pi_\theta(y_t|s_t)} {\pi_{\text{old}}(y_t|s_t)}
$$
假设某个回答的 Advantage 是正数：

\[ A_t=2 \]

说明这个回答值得鼓励。

训练后，模型可能出现这样的变化：

| 旧概率 | 新概率 | Ratio |
| ------ | ------ | ----- |
| 0.2    | 0.22   | 1.1   |
| 0.2    | 0.3    | 1.5   |
| 0.2    | 0.6    | 3.0   |
| 0.2    | 0.9    | 4.5   |

问题来了：

如果模型发现某个回答很好，就不断提高它的概率，会发生什么？

- 模型可能过度偏向某种回答。
- 策略更新可能过大。
- 训练过程可能不稳定。
- 模型可能出现能力退化或模式坍塌。

因此 PPO 引入了 Clipping。

### 1. Clipping 的基本原理

假设：$\epsilon=0.2$

那么 Ratio 的限制范围就是：$ [1-\epsilon,1+\epsilon]$

也就是： [0.8,1.2] 

Clipping 操作：$ \operatorname{clip}(r_t,0.8,1.2)$



Ratio 的截断效果（假设 ε = 0.2）

原始 Ratio：0.5  截断到下界  →  0.8

原始 Ratio：0.9  保持不变  →  0.9

原始 Ratio：1.1  保持不变  →  1.1

原始 Ratio：1.5  截断到上界  →  1.2

但这里有一个非常重要的细节：

PPO / GRPO 并不是简单地把 Ratio 截断后就直接计算 Loss，而是同时计算原始目标和截断目标，再取两者的较小值。

### 2. 完整的 Clipping 目标

$$
J_{\text{clip}}(\theta) = \mathbb E_t \left[ \min \left( r_t A_t, \operatorname{clip}(r_t,1-\epsilon,1+\epsilon)A_t \right) \right]
$$

这里是要最大化的目标。

我们分两种情况。

情况 A：Advantage 为正

\[ A_t=2 \]

| Ratio | 原始目标 | Clipped 目标 | 最终取值 |
| ----- | -------- | ------------ | -------- |
| 1.1   | 2.2      | 2.2          | 2.2      |
| 1.5   | 3.0      | 2.4          | 2.4      |
| 2.0   | 4.0      | 2.4          | 2.4      |

当模型已经大幅提高优秀回答的概率时，Clipping 会限制它继续从这个样本中获得额外的优化收益。

情况 B：Advantage 为负

\[ A_t=-2 \]

| Ratio | 原始目标 | Clipped 目标 | 最终取值 |
| ----- | -------- | ------------ | -------- |
| 0.9   | -1.8     | -1.8         | -1.8     |
| 0.5   | -1.0     | -1.6         | -1.6     |

当模型已经大幅降低一个差回答的概率时，也会限制它继续从这个样本中获得额外的优化收益。

注意：Clipping 并不是强制把 Ratio 永远限制在 0.8～1.2。它是限制优化目标中的收益，并不意味着实际 Ratio 一定不会超出这个范围。



## KL 正则项：为什么要限制模型偏离参考模型？

Clipping 解决的是新旧策略更新幅度的问题。

但还有另一个问题：

如果模型持续优化 Reward，它会不会逐渐偏离原本的语言模型能力？

举个例子。

假设我们有一个经过 SFT 的模型：

- 原本回答自然、流畅、符合语言习惯。
- 经过大量强化学习训练后，模型发现某些特殊表达更容易获得奖励。
- 于是它开始过度使用这些表达。
- 最终可能出现语言能力退化、回答风格异常等问题。

这就是 Reward Optimization 可能带来的问题之一。

因此引入 KL 正则项。

### 1. 什么是 KL Divergence？

KL Divergence（Kullback-Leibler Divergence）是一种衡量两个概率分布差异的指标。

在 GRPO 中，通常比较：

- 当前策略：\(\pi_\theta\)
- 参考策略：\(\pi_{\text{ref}}\)

公式：
$$
D_{\mathrm{KL}} (\pi_\theta\|\pi_{\mathrm{ref}}) = \mathbb E_{y\sim\pi_\theta} \left[ \log \frac{\pi_\theta(y|x)} {\pi_{\mathrm{ref}}(y|x)} \right]
$$
直观理解：

当前模型和参考模型对各种回答的概率分配差异有多大。

参考模型与当前模型

以下数字仅用于说明分布变化

| 回答   | 参考模型 | 当前模型 |
| ------ | -------- | -------- |
| 回答 A | 0.5      | 0.8      |
| 回答 B | 0.3      | 0.1      |
| 回答 C | 0.2      | 0.1      |

当前模型明显改变了原来的概率分布，因此产生了 KL Divergence。

KL Divergence 有几个特点：

- KL ≥ 0。
- 两个分布完全相同时，KL = 0。
- 差异越大，KL 通常越大。
- KL 不对称，即 $D_{KL}(P\|Q)\neq D_{KL}(Q\|P)$。

### 2. KL 正则项如何进入 Loss？

现在我们希望模型：

1. 尽量生成高 Reward 的回答。
2. 同时不要偏离参考模型太远。

因此目标可以写成：
$$
J(\theta) = J_{\text{clip}}(\theta) - \beta D_{\mathrm{KL}} (\pi_\theta\|\pi_{\mathrm{ref}})
$$
其中：

\[ \beta \]

是 KL 系数。

它控制模型对偏离参考模型的惩罚力度。

- β 大：更重视保持参考模型的行为。
- β 小：允许模型更自由地优化 Reward。

如果使用最小化 Loss 的形式：
$$
\mathcal L(\theta) = -J_{\text{clip}}(\theta) + \beta D_{\mathrm{KL}} (\pi_\theta\|\pi_{\mathrm{ref}})
$$
这样就能同时实现策略优化和参考模型约束。



## 三、Clipping 和 KL 到底有什么区别？

这是最值得记住的部分。

#### Clipping

约束当前策略相对于旧策略的==单次更新==

比较对象：
$$
\pi_\theta \quad \text{vs.}\quad \pi_{\text{old}}
$$
关注：这次更新是不是太大？



#### KL Regularization

约束当前策略相对于参考策略的==整体偏离==

比较对象：
$$
\pi_\theta \quad \text{vs.}\quad \pi_{\text{ref}}
$$
关注：训练后的模型是否偏离原始参考模型太远？

可以这样记：

- Clipping：别一步走太远。
- KL：别走得离原来的方向太远。

而且两者不是互相替代的关系，可以同时使用。



## 四、把 GRPO Loss 拼起来

现在你已经理解了主要组成部分。

一个常见的 GRPO 目标可以写成：
$$
\begin{aligned} \mathcal L(\theta) = -\mathbb E_t\bigg[ &\min\big( r_t A_t,\\ &\operatorname{clip}(r_t,1-\epsilon,1+\epsilon)A_t \big) \bigg]\\ &+\beta D_{\mathrm{KL}} (\pi_\theta\|\pi_{\mathrm{ref}}) \end{aligned}
$$


这里展示的是带 KL 正则项的常见形式，不同 GRPO 实现可能采用不同的 KL 估计方式、聚合方式，甚至不使用显式 KL 项。

GRPO 各部分职责

| 组成              | 作用               |
| ----------------- | ------------------ |
| Reward            | 评价回答           |
| Advantage         | 判断回答的相对优势 |
| Probability Ratio | 衡量策略变化       |
| Clipping          | 限制优化收益       |
| KL                | 约束参考策略偏离   |
| Loss              | 综合形成优化目标   |
| Gradient          | 更新模型参数       |





## 三者有一个共同基础：都使用 Probability Ratio（概率比）和 Advantage 来构造策略优化目标，只是梯度计算方式不同。

| **loss**              | **优化目标**                                         | **稳定性手段**            | **适合用来观察什么**                 |
| --------------------- | ---------------------------------------------------- | ------------------------- | ------------------------------------ |
| `importance_sampling` | 直接最大化 `ratio * advantage`                       | 没有明显限速              | reward 信号最直接怎么推动 token 概率 |
| `ppo`                 | 最大化 clipped surrogate objective                   | clip ratio 对策略更新限速 | 同样 reward 下，保守更新是否更稳     |
| `cispo`               | 最大化 `detach(clipped_ratio) * logprob * advantage` | ratio clip 后只当固定权重 | custom loss 如何控制梯度形态         |

| Loss                  | 核心计算                                                     | 本质区别                                          |
| --------------------- | ------------------------------------------------------------ | ------------------------------------------------- |
| `importance_sampling` | \(r_t A_t\)                                                  | 直接用概率比加权 Advantage                        |
| `ppo`                 | \(\min(r_t A_t,\operatorname{clip}(r_t)A_t)\)                | 对策略更新幅度进行限制                            |
| `cispo`               | \(\operatorname{detach}(\operatorname{clip}(r_t)) A_t \log \pi_\theta\) | 将裁剪后的 ratio 作为固定权重，不让它参与反向传播 |

这里：
$$
r_t(\theta)= \frac{\pi_\theta(a_t|s_t)} {\pi_{\text{old}}(a_t|s_t)}
$$


### 三者的梯度区别

这是最值得理解的地方。

1. Importance Sampling

$$
\mathcal{L}=-r_t A_t
$$

直接通过 ratio 计算梯度：
$$
\nabla_\theta \mathcal{L} =-A_t\nabla_\theta r_t
$$
没有 clipping。



2. PPO

$$
\mathcal{L}= -\min(r_t A_t,\operatorname{clip}(r_t,1-\epsilon,1+\epsilon)A_t)
$$

通过 clipping 限制过大的策略更新。

注意：PPO 并不是简单地把所有 ratio 裁剪后再计算 loss，而是通过 min 操作，根据 Advantage 的正负选择优化分支。



3. CISPO

$$
\mathcal{L}= -\operatorname{detach}(\operatorname{clip}(r_t)) A_t\log\pi_\theta(a_t|s_t)
$$

它的特点是：

- ratio 负责计算权重。
- clipping 负责限制权重。
- detach 阻止梯度通过 ratio 反向传播。
- logprob 负责提供策略梯度。





GRPO 是一种强化学习算法，而 `importance_sampling`、`ppo`、`cispo` 是不同的策略优化目标（Policy Optimization Objective）或 Loss 实现方式。`ppo` 是最典型、最常见的 GRPO Loss 实现。



## 为什么这个 Loss 被称为 PPO Loss？

因为 GRPO 借鉴了 PPO 的策略优化目标。

我们先看 PPO：
$$
\mathcal{L}_{PPO} = -\mathbb{E}\left[ \min\left( r_t A_t, \operatorname{clip}(r_t,1-\epsilon,1+\epsilon)A_t \right) \right]
$$


再看 GRPO：
$$
\mathcal{L}_{GRPO} = -\mathbb{E}\left[ \min\left( r_t A_t, \operatorname{clip}(r_t,1-\epsilon,1+\epsilon)A_t \right) \right] +\beta D_{KL}
$$


你会发现，两者的核心策略优化公式是一样的。

区别不在于这个 Loss，而在于 Advantage 的计算方式。

PPO

Reward / Return

Value Function（Critic）

Advantage（GAE 等方法）

GRPO

同一个 Prompt 采样多个回答

Group Rewards

Group Normalization

Group-relative Advantage

共同的策略优化部分

Probability Ratio

PPO Clipped Surrogate Objective

Policy Gradient Update

因此：

- PPO：使用 Critic 等方法估计 Advantage，再通过 clipped surrogate 更新策略。
- GRPO：使用组内奖励计算 Advantage，再通过同样的 clipped surrogate 更新策略。

GRPO 的核心创新是不需要额外训练一个 Value Model（Critic），而是利用组内奖励构造 Advantage，并不是重新发明了一套 PPO Loss



## logprob

假设：

- $x$：Prompt
- $y=(y_0,y_1,\dots,y_{L-1})$：Completion
- $y_{<t}$：Completion 中当前 Token 之前的所有 Token。

那么模型生成 Completion 的过程可以表示为：
$$
\pi_\theta(y|x)= \prod_{t=0}^{L-1} \pi_\theta(y_t|x,y_{<t})
$$
也就是说，模型生成一个 Completion，实际上是逐个 Token 预测的。

例如：

Prompt：

```
What is 2 + 3?
```

Completion：

```
The answer is 5.
```

模型生成 Completion 时：

| Token  | 模型预测条件                   | 预测结果 |
| ------ | ------------------------------ | -------- |
| The    | Prompt                         | The      |
| answer | Prompt + The                   | answer   |
| is     | Prompt + The + answer          | is       |
| 5      | Prompt + The + answer + is     | 5        |
| .      | Prompt + The + answer + is + 5 | .        |

每个 Token 都有一个条件概率：

\[ P(y_t|x,y_{<t}) \]

取对数后：

\[ \log P(y_t|x,y_{<t}) \]

这就是代码要计算的东西。

### Old / Current / Reference 为什么共用一个函数？

先看这三个概念：

| 类型      | 使用的模型      | 是否计算梯度 | 用途                        |
| --------- | --------------- | ------------ | --------------------------- |
| Old       | 更新前的 Policy | 否           | 计算 Probability Ratio 分母 |
| Current   | 当前 Policy     | 是           | 计算 Policy Loss            |
| Reference | 冻结的参考策略  | 否           | 计算 KL Divergence          |

它们实际上都需要完成同一件事情：

\[ \log \pi(y_t|x,y_{<t}) \]

区别只是传进来的模型状态不同。

例如：

- Old：训练更新前，计算一次 Log Probability，保存下来。
- Current：训练过程中重新计算 Log Probability，需要保留计算图，以便反向传播。
- Reference：关闭 LoRA Adapter，计算参考模型的 Log Probability。

因此，没必要写三个不同的函数。

只需要通过模型状态和 `requires_grad` 控制计算方式即可。





先理解一个基本原理：

Causal Language Model 的 logits[:, t] 预测的是 sequence_ids[:, t+1]。

例如：

```
Token:
位置       0     1     2     3     4     5
内容       A     B     C     D     E     F

Logits:
位置       0     1     2     3     4     5
预测       B     C     D     E     F     下一个Token
```

因此，假设：

```
Prompt     = A B C
Completion = D E F
```

其中：

```
prompt_len = 3
```

模型要预测 Completion：

| Completion Token | 应使用的 Logits |
| ---------------- | --------------- |
| D（位置3）       | logits[:, 2, :] |
| E（位置4）       | logits[:, 3, :] |
| F（位置5）       | logits[:, 4, :] |

因此需要截取：

```
logits[:, 2:5, :]
```

而代码：

```
logits[:, prompt_len - 1 : -1, :]
```

正好就是：

```
logits[:, 2:-1, :]
```

得到三个位置：

```
logits[:, 2, :]
logits[:, 3, :]
logits[:, 4, :]
```



#### logits[:, 2, :] 是什么意思？

首先回忆 logits 的形状：

```
logits.shape = [1, 8, 1000]
```

它是一个三维 Tensor。

三个维度分别是：

| 维度    | 含义                   |
| ------- | ---------------------- |
| 第 0 维 | Batch Size = 1         |
| 第 1 维 | Sequence Length = 8    |
| 第 2 维 | Vocabulary Size = 1000 |









"""
首次启动时会自动下载 `openai/gsm8k`，并使用本地 Hugging Face 缓存。

原始 GSM8K：
{    "question": "...",    "answer": "推理过程...\n#### 72"}



不同训练方法需要不同的数据组织形式。
方法  需要的数据结构 GSM8K 转换方式
SFT Prompt + Completion Question + Answer
DPO Prompt + Chosen + Rejected  构造回答偏好对
PPO Prompt + Reward Question + 模型生成回答 + Reward
GRPO    Prompt + Group Responses + Rewards  Question + 多次采样 + 奖励
RLVR    Prompt + Verifiable Reward  Question + 答案验证器

例如，SFT 可以这样转换：
def process_sft(sample):    return {        "prompt": sample["question"],        "completion": sample["answer"]    }sft_dataset = train_dataset.map(process_sft)print(sft_dataset[0])



GRPO 则不需要把原始答案直接作为模型的监督 Completion，而是将问题作为 Prompt：
def process_grpo(sample):    return {        "prompt": sample["question"]    }grpo_dataset = train_dataset.map(process_grpo)



之后由模型针对每个 Prompt 生成多条回答，再由 Reward Function 进行评分。
"""

from datasets import load_dataset

1. Load

dataset = load_dataset("openai/gsm8k", "main")

2. Split

print("=== Dataset Overview ===")

查看有哪些 Split

print(dataset.keys())

查看每个 Split 的样本数量

for split, ds in dataset.items():
    print(split, len(ds))

3. Features

train = dataset["train"]
print("\n=== Features ===")

查看基本信息

print(train)

查看每个字段的数据类型

print(train.features)

查看字段名称

print(train.column_names)

4. Sample

print("\n=== Sample ===")

查看第一条数据

sample = train[0]
print(sample)

查看前 10 条

print(train.select(range(10)))

5. Extract final answer

answer = sample["answer"]
reasoning, final_answer = answer.rsplit("####", 1)

print("\n=== Parsed Answer ===")
print("Reasoning:", reasoning.strip())
print("Final Answer:", final_answer.strip())

6. Dataset statistics

print("\n=== Statistics ===")
print("Rows:", train.num_rows)
print("Columns:", train.num_columns)

7. 转成 Pandas DataFrame

df = train.to_pandas()

print(df.head())
print(df.info())





"""Log Probability：计算 Completion 中每个 token 的 log π(y_t | x, y_<t)。

Old / Current / Reference 三种 log prob 都由这一个函数算出，区别只在于：

- Old       ：更新前、Adapter 开启、no_grad
- Current   ：训练时、Adapter 开启、保留计算图
- Reference ：Adapter 关闭、no_grad（见 model.get_reference_log_probs）
  """

import torch
from transformers import PreTrainedModel


def compute_log_probs(
    model: PreTrainedModel,
    sequence_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    prompt_len: int,
    requires_grad: bool = False,
) -> torch.Tensor:
    """
    sequence_ids: 模型不能直接处理字符串，需要先通过 Tokenizer 将文本转换为 Token ID。
    模型生成多个回答，这些回答就叫 Completions。
    

​    logits[:, t] 预测的是 token[t + 1]，所以第一个 completion token（位置 P）
​    由 logits[:, P - 1] 预测，最后一个 logits 没有对应的目标 token：

​        tokens : x_0 ... x_{P-1} | y_0     y_1  ...  y_{L-1}
​        logits :         l_{P-1} | l_P ... l_{P+L-2}  (l_{P+L-1} 丢弃)
​    
​    Logits 是模型对每个位置的下一个 Token 的原始预测分数。
​    sequence_ids.shape = [1, 8]
​    logits.shape = [1, 8, vocab_size]
​    输入有 8 个 Token，模型会在每个位置产生一个长度为 vocab_size 的预测向量
​    Logit 是原始分数，可以为负，通过 Softmax 才能将这些分数转换为概率
​    
​    返回 [G, L]，与 completion token 一一对齐（L = 序列长度 - prompt_len）。
​    """
​    with torch.set_grad_enabled(requires_grad):
​        logits = model(
​            input_ids=sequence_ids,
​            attention_mask=attention_mask,
​            use_cache=False,
​        ).logits  # 调用模型进行前向传播，得到模型输出对象，从输出对象中取出 logits（三维 Tensor）。

只取预测 completion 的那段 logits，避免对 prompt 部分做 vocab 级 log_softmax  处理 Prompt 和 Response 的边界，只保留 Response Token 的 Log Probability。

​        logits = logits[:, prompt_len - 1 : -1, :].float()  # 不取最后一个 Logits？最后一个 Logits 预测的是 Completion 之后的下一个 Token，而我们只需要计算已经生成的 Completion。
​        target_ids = sequence_ids[:, prompt_len:]  # 获取 Completion 的 Token ID，logits 和 target_ids 一一对应

​        log_probs = torch.log_softmax(logits, dim=-1)  # 将模型的原始 Logits 转换为 Log Probability，可以直接得到每个 Token 的 Log Probability。在最后一个维度上计算，也就是 Vocabulary 维度
​        token_log_probs = log_probs.gather(  # 取出目标 Token 的 Log Probability
​            dim=-1, index=target_ids.unsqueeze(-1)  # 每个位置都有 1000 个 Token 的概率。但是我们真正想要的是：模型实际生成的那个 Token 的概率，而不是整个词表的概率分布。
​        ).squeeze(-1)
​    return token_log_probs
