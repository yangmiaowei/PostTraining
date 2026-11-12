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
