"""模型加载与策略管理。

Base Model（冻结）
    ├── LoRA Enabled  -> Policy Model（可训练）
    └── LoRA Disabled -> Reference Policy（始终是初始策略）

Reference Policy 不是第二份模型，而是关闭 Adapter 后的同一个 Base Model，因此不额外占显存。
"""

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerBase

from config import GRPOConfig
from logprob import compute_log_probs


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _get_dtype(device: torch.device) -> torch.dtype:
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float32


def load_model(config: GRPOConfig) -> tuple[PeftModel, PreTrainedTokenizerBase]:
    device = get_device()
    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        config.model_name,
        dtype=_get_dtype(device),
    ).to(device)

    lora_config = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=config.lora_target_modules,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_config)

    if config.gradient_checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        # Base 的 embedding 被冻结，需要让输入带梯度，checkpoint 段内的 LoRA 才能收到梯度。
        model.enable_input_require_grads()

    model.print_trainable_parameters()
    model.eval()
    return model, tokenizer


def get_policy_model(model: PeftModel) -> PeftModel:
    """Policy = Base + 当前 LoRA Adapter，PeftModel 默认就处于 Adapter 开启状态。"""
    return model


def get_trainable_parameters(model: PeftModel) -> list[torch.nn.Parameter]:
    return [p for p in model.parameters() if p.requires_grad]


@torch.no_grad()
def get_reference_log_probs(
    model: PeftModel,
    sequence_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    prompt_len: int,
) -> torch.Tensor:
    """关闭 LoRA Adapter 后计算 log prob，即 Reference Policy（初始策略）的 log prob。"""
    with model.disable_adapter():
        return compute_log_probs(
            model, sequence_ids, attention_mask, prompt_len, requires_grad=False
        )

# class GRPOModel:

#     def __init__(self, model_name):
#         ...

#     def generate(self, prompt):
#         ...

#     def get_log_probs(self, prompt_ids, response_ids):
#         ...

#     def get_ref_log_probs(self, prompt_ids, response_ids):
#         ...

#     def save(self, path):
#         ...
