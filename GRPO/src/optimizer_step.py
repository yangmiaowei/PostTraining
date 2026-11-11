from torch.optim import AdamW

optimizer = AdamW(
    model.parameters(),
    lr=config.learning_rate,
    betas=(config.beta1, config.beta2),
)

optimizer.zero_grad()

loss.backward()

optimizer.step()