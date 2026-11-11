def train_one_group(episodes):

    optimizer.zero_grad()

    for episode in episodes:

        new_log_probs = model.get_log_probs(
            episode.prompt_ids,
            episode.response_ids
        )

        loss = grpo_loss(
            new_log_probs,
            episode.old_log_probs,
            episode.ref_log_probs,
            episode.advantage
        )

        (loss / len(episodes)).backward()

    optimizer.step()

先完成整个 Group 的生成、Reward 和 Advantage 计算。

然后逐条计算 Loss，累积梯度，最后只执行一次 optimizer.step()。

这样在一次 Group 更新过程中，所有 Response 使用的都是同一份更新前的策略参数，避免逐条更新导致 Old Policy 与 New Policy 的对应关系混乱。