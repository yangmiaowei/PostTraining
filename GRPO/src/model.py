
负责：
- 加载基础模型。
- 加载 Tokenizer。
- 添加 LoRA。
- 设置训练参数。
- 获取 Policy 和 Reference Policy。



def load_model():
    ...

def get_policy_model():
    ...

def get_reference_log_probs():
    ...



Base Model
    │
    ├── LoRA Enabled
    │       ↓
    │   Policy Model
    │       ↓
    │   可训练
    │
    └── LoRA Disabled
            ↓
        Reference Policy
            ↓
        冻结


建议把模型包装成一个类：
class GRPOModel:

    def __init__(self, model_name):
        ...

    def generate(self, prompt):
        ...

    def get_log_probs(self, prompt_ids, response_ids):
        ...

    def get_ref_log_probs(self, prompt_ids, response_ids):
        ...

    def save(self, path):
        ...

这里有一个很重要的设计：

Policy Model

(参与训练)

Base Model + LoRA Adapter



Reference Policy

(冻结)

同一个 Base Model，禁用 LoRA Adapter 后计算概率。

Reference Policy 的作用是约束当前策略不要偏离初始模型太远。

这里的 get_log_probs() 需要做的事情是：
需要正确处理 Prompt 和 Response 的边界，只保留 Response Token 的 Log Probability。
outputs = model(input_ids)

logits = outputs.logits

log_probs = torch.log_softmax(
    logits[:, :-1],
    dim=-1
)

token_log_probs = log_probs.gather(
    dim=-1,
    index=input_ids[:, 1:].unsqueeze(-1)
).squeeze(-1)
例如：
完整输入：
[Prompt Tokens] + [Response Tokens]

参与 GRPO Loss：
                  [Response Tokens]

不能把 Prompt Token 的 Log Probability 也纳入策略优化。

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

tokenizer = AutoTokenizer.from_pretrained(config.base_model)

model = AutoModelForCausalLM.from_pretrained(
    config.base_model,
    torch_dtype=torch.bfloat16,
    device_map="auto",
)

lora_config = LoraConfig(
    r=config.lora_rank,
    lora_alpha=16,
    target_modules=["q_proj", "v_proj"],
    task_type="CAUSAL_LM",
)

model = get_peft_model(model, lora_config)

# 加载 New Policy
# 加载的是待训练模型。

# train() 设置训练模式，`requires_grad_(True)` 开启参数梯度计算。
self.new_policy_model = AutoModelForCausalLM.from_pretrained(
    self.pretrained_model_path,
    torch_dtype=self.dtype,
    _attn_implementation="sdpa"
)

self.new_policy_model.train()
self.new_policy_model.requires_grad_(True)

# lora添加
lora_config = LoraConfig(
    r=self.lora_rank,
    lora_alpha=self.lora_alpha,
    target_modules=[
        "q_proj", "v_proj", "k_proj", "o_proj",
        "gate_proj", "down_proj", "up_proj"
    ],
    lora_dropout=0.1,
    bias="none",
    task_type="CAUSAL_LM"
)

self.new_policy_model = get_peft_model(
    self.new_policy_model,
    lora_config
)
# DeepSpeed 初始化
self.model_engine, self.optimizer, _, self.scheduler = (
    deepspeed.initialize(
        model=self.new_policy_model,
        model_parameters=model_parameters,
        config=ds_config
    )
)
# DeepSpeed 在这里接管训练模型、优化器以及分布式训练管理。

# 因此，原来 PyTRIO 的：
# training_client.forward_backward(...)training_client.optim_step(...)


# 在这里被拆成：
self.model_engine.backward(loss)
self.model_engine.step()