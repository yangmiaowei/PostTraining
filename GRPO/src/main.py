for step in range(effective_steps):

    # 1. 获取 Batch
    batch_rows = pick_batch(...)

    # 2. Rollout
    all_samples = []
    for row in batch_rows:
        samples = run_rollout_group(...)
        all_samples.extend(samples)

    # 3. 计算 Advantage
    advantages = compute_group_advantages(...)

    # 4. 构造训练数据
    datums = build_grpo_datum(...)

    # 5. Forward
    outputs = model(...)

    # 6. Compute Loss
    loss = compute_grpo_loss(...)

    # 7. Backward
    loss.backward()

    # 8. Optimizer Step
    optimizer.step()
    optimizer.zero_grad()

    # 9. Logging
    swanlab.log(...)

# 10. Save
model.save_pretrained(...)

def main(config: GRPOConfig) -> None:
    np.random.seed(config.seed)

    print("Loading GSM8K dataset...")
    train_data = load_gsm8k_train()
    print(f"Loaded {len(train_data)} GSM8K training examples")
    effective_steps = get_num_steps(train_data, config)
    run_name = build_run_name(config, effective_steps)
    print(f"Run / weights name: {run_name}")
    if config.all_data:
        print(
            f"All-data mode: {effective_steps} steps will cover "
            f"{len(train_data)} examples once"
        )

    print("Creating PyTRIO clients...")
    service_client = trio.ServiceClient()
    training_client = service_client.create_lora_training_client(
        base_model=config.base_model,
        rank=config.lora_rank,
    )
    tokenizer = training_client.get_tokenizer()

    sampling_params = trio.SamplingParams(
        max_tokens=config.max_tokens,
        temperature=config.temperature,
        top_p=config.top_p,
        stop=get_stop_sequences(tokenizer),
    )
    adam_params = trio.AdamParams(
        learning_rate=config.learning_rate,
        beta1=config.beta1,
        beta2=config.beta2,
    )
    swanlab_run = init_swanlab_run(
        config=config,
        effective_steps=effective_steps,
        dataset_size=len(train_data),
        run_name=run_name,
    )

    try:
        for step in range(effective_steps):
            batch_rows = pick_batch(
                train_data,
                step,
                config.batch_size,
                config.all_data,
            )

            # 采样必须使用当前策略，所以每个 step 先保存临时匿名 LoRA 权重并创建 sampler。
            sampling_client = training_client.save_weights_and_get_sampling_client()

            datums: list[trio.Datum] = []
            prompt_mean_rewards: list[float] = []
            rollout_lengths: list[int] = []
            n_degenerate = 0

            for row in tqdm(batch_rows, desc=f"GRPO step {step}", unit="prompt"):
                prompt_tokens = build_prompt(tokenizer, row["question"])
                ground_truth = extract_gsm8k_answer(row["answer"])
                rollout_samples = run_rollout_group(
                    sampling_client=sampling_client,
                    tokenizer=tokenizer,
                    prompt_tokens=prompt_tokens,
                    ground_truth=ground_truth,
                    sampling_params=sampling_params,
                    group_size=config.group_size,
                )

                rollout_lengths.extend(len(sample.tokens) for sample in rollout_samples)
                rewards = [sample.reward for sample in rollout_samples]
                prompt_mean_reward = sum(rewards) / len(rewards)
                prompt_mean_rewards.append(prompt_mean_reward)

                # 同一题 group 内 reward 完全一样时，advantage 全为 0，没有训练信号，直接跳过。
                if all(sample.advantage == 0.0 for sample in rollout_samples):
                    n_degenerate += 1
                    continue

                for sample in rollout_samples:
                    datums.append(build_grpo_datum(prompt_tokens, sample))

            if datums:
                # importance_sampling / ppo 都使用 PyTRIO 内置 loss，同一套 GRPO datum 可复用。
                if config.loss_fn in BUILTIN_LOSS_FNS:
                    fwd_bwd_future = training_client.forward_backward(
                        datums,
                        loss_fn=config.loss_fn,
                    )
                # CISPO 走本地 custom loss：forward datums 只保留 target_tokens，
                # rollout 旧 logprobs 和 advantages 通过闭包传给 loss_fn。
                elif config.loss_fn == "cispo":
                    custom_datums = [
                        build_custom_forward_datum(datum) for datum in datums
                    ]
                    sampling_logprobs_list = [
                        get_float_tensor_values(datum, "logprobs") for datum in datums
                    ]
                    advantages_list = [
                        get_float_tensor_values(datum, "advantages") for datum in datums
                    ]
                    fwd_bwd_future = training_client.forward_backward_custom(
                        custom_datums,
                        make_cispo_loss_fn(
                            sampling_logprobs_list=sampling_logprobs_list,
                            advantages_list=advantages_list,
                            clip_low_threshold=config.cispo_clip_low_threshold,
                            clip_high_threshold=config.cispo_clip_high_threshold,
                        ),
                    )
                else:
                    raise ValueError(f"Unsupported loss function: {config.loss_fn}")

                # 同步版 PyTRIO：提交远程前向/反向和优化器更新后，显式 `.result()` 等待完成。
                optim_future = training_client.optim_step(adam_params)
                fwd_bwd_result = fwd_bwd_future.result()
                optim_future.result()
                loss_metrics = dict(fwd_bwd_result.metrics)
            else:
                loss_metrics = {}

            loss_mean = get_numeric_metric(loss_metrics, "loss_mean")
            train_tokens = count_train_tokens(datums)
            mean_reward = sum(prompt_mean_rewards) / len(prompt_mean_rewards)
            avg_gen_len = (
                sum(rollout_lengths) / len(rollout_lengths)
                if rollout_lengths
                else 0.0
            )
            # 退化 group 指同一道题的所有回答 reward 都一样，advantage 全为 0，没有相对优劣信号。
            # 这个比例越高，说明当前 batch 里真正用于 GRPO 学习的题目越少。
            frac_degenerate = n_degenerate / len(prompt_mean_rewards)
            if swanlab_run is not None:
                log_payload = {
                    "reward": mean_reward,
                    "frac_degenerate": frac_degenerate,
                    "rollout/avg_gen_len": avg_gen_len,
                    "datums": len(datums),
                    "train_tokens": train_tokens,
                    **{
                        key if key.startswith("cispo/") else f"trainer/{key}": value
                        for key, value in loss_metrics.items()
                        if key == "loss_mean" or key.startswith("cispo/")
                    },
                }
                if loss_mean is not None:
                    log_payload["loss"] = loss_mean
                    log_payload["loss_mean"] = loss_mean
                swanlab.log(log_payload, step=step)

            loss_mean_text = "n/a" if loss_mean is None else f"{loss_mean:.4f}"
            print(
                f"Step {step:2d} | reward: {mean_reward:.3f} | "
                f"degenerate: {frac_degenerate:.0%} | datums: {len(datums)} | "
                f"train_tokens: {train_tokens} | "
                f"avg_gen_len: {avg_gen_len:.1f} | "
                f"loss_mean: {loss_mean_text} | loss_fn: {config.loss_fn}"
            )

        print("Saving final LoRA weights for sampler...")
        final_weights = training_client.save_weights_for_sampler(
            name=run_name
        ).result()
        print(f"Saved weights name: {run_name}, path: {final_weights.path}")
    finally:
        if swanlab_run is not None:
            swanlab_run.finish()


if __name__ == "__main__":
    cli_config = parse_args()
    start_main_time = time.time()
    main(cli_config)
    end_main_time = time.time()
    print("#" * 50)
    print("# all done")
    print(f"# train cost {end_main_time - start_main_time:.2f}s")
    print("#" * 50)
