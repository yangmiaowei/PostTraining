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
    """
    sequence_ids: 模型不能直接处理字符串，需要先通过 Tokenizer 将文本转换为 Token ID。
    模型生成多个回答，这些回答就叫 Completions。
    

    logits[:, t] 预测的是 token[t + 1]，所以第一个 completion token（位置 P）
    由 logits[:, P - 1] 预测，最后一个 logits 没有对应的目标 token：

        tokens : x_0 ... x_{P-1} | y_0     y_1  ...  y_{L-1}
        logits :         l_{P-1} | l_P ... l_{P+L-2}  (l_{P+L-1} 丢弃)
    
    Logits 是模型对每个位置的下一个 Token 的原始预测分数。
    sequence_ids.shape = [1, 8]
    logits.shape = [1, 8, vocab_size]
    输入有 8 个 Token，模型会在每个位置产生一个长度为 vocab_size 的预测向量
    Logit 是原始分数，可以为负，通过 Softmax 才能将这些分数转换为概率
    
    返回 [G, L]，与 completion token 一一对齐（L = 序列长度 - prompt_len）。
    """
    with torch.set_grad_enabled(requires_grad):
        logits = model(
            input_ids=sequence_ids,
            attention_mask=attention_mask,
            use_cache=False,
        ).logits  # 调用模型进行前向传播，得到模型输出对象，从输出对象中取出 logits（三维 Tensor）。

        # 只取预测 completion 的那段 logits，避免对 prompt 部分做 vocab 级 log_softmax  处理 Prompt 和 Response 的边界，只保留 Response Token 的 Log Probability。
        logits = logits[:, prompt_len - 1 : -1, :].float()  # 不取最后一个 Logits？最后一个 Logits 预测的是 Completion 之后的下一个 Token，而我们只需要计算已经生成的 Completion。
        target_ids = sequence_ids[:, prompt_len:]  # 获取 Completion 的 Token ID，logits 和 target_ids 一一对应

        log_probs = torch.log_softmax(logits, dim=-1)  # 将模型的原始 Logits 转换为 Log Probability，可以直接得到每个 Token 的 Log Probability。在最后一个维度上计算，也就是 Vocabulary 维度
        token_log_probs = log_probs.gather(  # 取出目标 Token 的 Log Probability
            dim=-1, index=target_ids.unsqueeze(-1)  # 每个位置都有 1000 个 Token 的概率。但是我们真正想要的是：模型实际生成的那个 Token 的概率，而不是整个词表的概率分布。
        ).squeeze(-1)
    return token_log_probs
