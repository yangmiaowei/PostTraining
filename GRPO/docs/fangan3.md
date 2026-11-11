
完整训练时，各个文件怎么交互？

| 文件 | 输入 | 输出 |
|--------|--------|--------|
| `dataset.py` | GSM8K 数据集 | 单条 Prompt、标准答案 |
| `model.py` | Prompt / Response Token IDs | 模型、Log Probability |
| `rollout.py` | Prompt、当前 Policy | G 个 Episode |
| `reward.py` | Response、标准答案 | Reward |
| `advantage.py` | G 个 Reward | G 个 Advantage |
| `loss.py` | 三种 Log Probability、Advantage | GRPO Loss |
| `trainer.py` | G 个 Episode | 一次或多次参数更新 |
| `evaluate.py` | 模型、测试集 | Accuracy 等评估指标 |
| `main.py` | 全部组件 | 完整训练过程 |




完整训练循环可以理解为：
for step in range(MAX_STEPS):

    # 1. 获取一道题
    prompt, ground_truth = dataset.get_sample(step)

    # 2. Rollout：采样 G 个回答
    episodes = rollout.generate_group(
        prompt,
        group_size=GROUP_SIZE
    )

    # 3. Reward：计算每个回答的奖励
    rewards = [
        reward.compute(ep.response, ground_truth)
        for ep in episodes
    ]

    # 4. Advantage：组内标准化
    advantages = advantage.compute(rewards)

    # 5. 保存奖励和优势
    for ep, r, a in zip(episodes, rewards, advantages):
        ep.reward = r
        ep.advantage = a

    # 6. Policy Optimization
    trainer.train_one_group(episodes)

    # 7. 记录训练指标
    logger.log(...)