"""Log Probability：计算 Completion 中每个 token 的 log π(y_t | x, y_<t)。

Old / Current / Reference 三种 log prob 都由这一个函数算出，区别只在于：
- Old       ：更新前、Adapter 开启、no_grad
- Current   ：训练时、Adapter 开启、保留计算图
- Reference ：Adapter 关闭、no_grad（见 model.get_reference_log_probs）
"""

import torch
from transformers import PreTrainedModel


def compute_log_probs(
    model: PreTrainedModel,
    sequence_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    prompt_len: int,
    requires_grad: bool = False,
) -> torch.Tensor:
    """返回 [G, L]，与 completion token 一一对齐（L = 序列长度 - prompt_len）。

    logits[:, t] 预测的是 token[t + 1]，所以第一个 completion token（位置 P）
    由 logits[:, P - 1] 预测，最后一个 logits 没有对应的目标 token：

        tokens : x_0 ... x_{P-1} | y_0     y_1  ...  y_{L-1}
        logits :         l_{P-1} | l_P ... l_{P+L-2}  (l_{P+L-1} 丢弃)
    """
    with torch.set_grad_enabled(requires_grad):
        logits = model(
            input_ids=sequence_ids,
            attention_mask=attention_mask,
            use_cache=False,
        ).logits

        # 只取预测 completion 的那段 logits，避免对 prompt 部分做 vocab 级 log_softmax
        logits = logits[:, prompt_len - 1 : -1, :].float()
        target_ids = sequence_ids[:, prompt_len:]

        log_probs = torch.log_softmax(logits, dim=-1)
        token_log_probs = log_probs.gather(
            dim=-1, index=target_ids.unsqueeze(-1)
        ).squeeze(-1)
    return token_log_probs
