loss = grpo_loss(
    ref_policy_log_probs=ref_policy_log_probs,
    old_policy_log_probs=old_policy_log_probs,
    new_policy_log_probs=new_policy_log_probs,
    attention_mask=attention_mask,
    advantages=advantages,
    prefix_len=prefix_len
)

这是整个 Demo 最值得你亲自实现的文件。

输入：
- New Log Probability
- Old Log Probability
- Reference Log Probability
- Advantage
先计算策略概率比：
\[
r_t(\theta)=
\exp(\log\pi_\theta-\log\pi_{\theta_{\rm old}})
\]
再计算 PPO Clip Objective：
\[
L_{\text{policy}}=
-\min\left(
r_t A,\,
\operatorname{clip}(r_t,1-\epsilon,1+\epsilon)A
\right)
\]
然后增加 KL Penalty：
\[
L_{\text{GRPO}}=
L_{\text{policy}}+\beta D_{\text{KL}}
\]
第一版可以使用 GRPO 常见的 KL 估计形式：
\[
D_{\text{KL}}=
\exp(\log\pi_{\rm ref}-\log\pi_\theta)
-(\log\pi_{\rm ref}-\log\pi_\theta)-1
\]
对 Response Token 进行 Mask 后求平均。


def grpo_loss(
    new_log_probs,
    old_log_probs,
    ref_log_probs,
    advantage,
    clip_eps,
    kl_coef
):
    ...