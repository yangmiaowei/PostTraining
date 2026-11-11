from vllm import LLM, SamplingParams

sampling_params = SamplingParams(
    max_tokens=config.max_tokens,
    temperature=config.temperature,
    top_p=config.top_p,
)

sampler = LLM(
    model=config.base_model,
    enable_lora=True,
)