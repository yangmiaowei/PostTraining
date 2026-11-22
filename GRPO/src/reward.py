"""规则奖励（RLVR）：答案正确 1.0，否则 0.0。不需要 Reward Model。"""

from fractions import Fraction

try:
    from math_verify import parse, verify
except ImportError:
    parse = verify = None


def extract_boxed(text: str) -> str | None:
    """取最后一个 \\boxed{...} 的内容，支持嵌套花括号，如 \\boxed{\\frac{1}{2}}。"""
    start = text.rfind("\\boxed{")
    if start == -1:
        return None
    i = start + len("\\boxed{")
    depth = 1
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i:j].strip()
    return None


def _to_number(text: str) -> float | None:
    cleaned = (
        text.replace(",", "")
        .replace("\\$", "")
        .replace("$", "")
        .replace("\\%", "")
        .replace("%", "")
        .strip()
        .rstrip(".")
    )
    try:
        return float(Fraction(cleaned))
    except (ValueError, ZeroDivisionError):
        return None


def compute_reward(completion: str, ground_truth: str) -> float:
    answer = extract_boxed(completion)
    if answer is None:
        return 0.0

    predicted, expected = _to_number(answer), _to_number(ground_truth)
    if predicted is not None and expected is not None:
        return 1.0 if abs(predicted - expected) < 1e-6 else 0.0

    # 非纯数字（如 \frac{3}{4}、\text{48 eggs}）交给 Math-Verify 做符号等价判断
    if verify is not None:
        return 1.0 if verify(parse(ground_truth), parse(f"${answer}$")) else 0.0
    return 0.0
