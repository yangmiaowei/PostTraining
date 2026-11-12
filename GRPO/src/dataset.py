import re
from typing import Any

import datasets
from datasets import DatasetDict

from config import GRPOConfig
from transformers import AutoTokenizer


QUESTION_SUFFIX = " Provide a numerical answer without units, written inside \\boxed{}."
FEWSHOT_PREFIX = [
    {"role": "user", "content": "How many r's are in strawberry?" + QUESTION_SUFFIX},
    {
        "role": "assistant",
        "content": (
            "<think>\n\n</think>\n\n"
            "Let's spell the word out and number all the letters: "
            "1) s 2) t 3) r 4) a 5) w 6) b 7) e 8) r 9) r 10) y. "
            "We have r's at positions 3, 8, and 9. "
            "There are three r's. \\boxed{3}"
        ),
    },
]


def _build_prompt(tokenizer: Any, question: str) -> str:
    messages = [
        *FEWSHOT_PREFIX,
        {"role": "user", "content": question + QUESTION_SUFFIX},
    ]
    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return prompt_text


def get_prompt(tokenizer: Any, example: dict) -> str:
    return _build_prompt(tokenizer, example["question"].strip())


def get_ground_truth(example: dict) -> str:
    """GSM8K 标准答案位于 `####` 之后，例如 "... #### 1,000" -> "1000"。"""
    match = re.search(r"####\s*(.+)", example["answer"])
    if match is None:
        raise ValueError(f"No GSM8K final answer found: {example['answer']!r}")
    return match.group(1).replace(",", "").strip()


def _to_prompt_and_answer(tokenizer: Any, example: dict) -> dict:
    return {"prompt": get_prompt(tokenizer, example), "ground_truth": get_ground_truth(example)}


def load_dataset(config: GRPOConfig) -> tuple[datasets.Dataset, datasets.Dataset]:
    """返回 (train_dataset, test_dataset)。train 打乱，test 固定取前 eval_size 条。"""
    dataset = datasets.load_dataset(config.dataset_name, config.dataset_config)
    if not isinstance(dataset, DatasetDict):
        raise TypeError(f"Expected DatasetDict, got {type(dataset)!r}")
    columns = dataset["train"].column_names

    tokenizer = AutoTokenizer.from_pretrained(config.model_name)

    train = dataset["train"].map(_to_prompt_and_answer, fn_kwargs={"tokenizer": tokenizer}, remove_columns=columns)
    train = train.shuffle(seed=config.seed)

    test = dataset["test"].map(_to_prompt_and_answer, fn_kwargs={"tokenizer": tokenizer}, remove_columns=columns)
    test = test.select(range(min(config.eval_size, len(test))))
    return train, test
