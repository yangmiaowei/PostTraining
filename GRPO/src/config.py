"""GRPO Demo 的全部超参数。只放配置，不放任何算法实现。"""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class GRPOConfig:
    # 模型
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"

    # 数据集：默认读取仓库内的 GRPO/data/gsm8k/{train,test}.parquet；
    # 设为 "openai/gsm8k" 则从 HF Hub 下载（此时 dataset_config 生效）
    dataset_name: str = str(Path(__file__).resolve().parent.parent / "data" / "gsm8k")
    dataset_config: str = "main"
    seed: int = 42

    # Rollout：一条 Prompt 采样 GROUP_SIZE 个回答（Group，不是训练 Batch）
    group_size: int = 4
    max_new_tokens: int = 512
    temperature: float = 1.0
    top_p: float = 1.0

    # GRPO
    epsilon: float = 0.2          # PPO-style ratio clip 范围
    beta: float = 0.01            # KL 惩罚系数
    adv_eps: float = 1e-4         # 组内标准化时防止除 0

    # 优化
    learning_rate: float = 1e-5
    max_grad_norm: float = 1.0
    max_steps: int = 300
    gradient_checkpointing: bool = True

    # LoRA
    lora_r: int = 8
    lora_alpha: int = 16
    # dropout 会让同一参数下两次前向的 log prob 不一致，导致 ratio 偏离 1，所以 RL 中关掉。
    lora_dropout: float = 0.0
    lora_target_modules: list[str] = field(
        default_factory=lambda: [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ]
    )

    # 评估
    eval_size: int = 100
    eval_max_new_tokens: int = 512

    # 输出与日志
    output_dir: str = "outputs"
    use_swanlab: bool = False
    swanlab_project: str = "grpo-minimal-demo"


DEBUG_MODEL_NAME = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"


def debug_config() -> GRPOConfig:
    """本地（Mac / CPU）验证代码能否跑通用的配置。

    默认模型是随机初始化的 tiny Qwen2（约 2.4M 参数），与 Qwen2.5 共用 tokenizer 和
    chat template，走的代码路径与正式模型完全一致；但它答不对题，reward 恒为 0。
    """
    return GRPOConfig(
        model_name=DEBUG_MODEL_NAME,
        max_new_tokens=32,
        max_steps=3,
        eval_size=3,
        eval_max_new_tokens=32,
        gradient_checkpointing=False,
        output_dir="outputs_debug",
    )
