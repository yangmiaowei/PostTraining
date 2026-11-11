outputs = model(
    input_ids=input_ids,
    attention_mask=attention_mask,
)

logits = outputs.logits

loss = compute_grpo_loss(
    logits=logits,
    old_logprobs=old_logprobs,
    advantages=advantages,
    response_mask=response_mask,
)

loss.backward()




optimizer.zero_grad()

loss.backward()

optimizer.step()