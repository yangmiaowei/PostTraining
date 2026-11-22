"""GSM8K 加载：每条样本整理成 {"prompt", "ground_truth"}，不使用 DataLoader / Batch。"""

import re
from pathlib import Path

import datasets

from config import GRPOConfig


def get_prompt(example: dict) -> str:
    return example["question"].strip()


def get_ground_truth(example: dict) -> str:
    """GSM8K 标准答案位于 `####` 之后，例如 "... #### 1,000" -> "1000"。"""
    match = re.search(r"####\s*(.+)", example["answer"])
    if match is None:
        raise ValueError(f"No GSM8K final answer found: {example['answer']!r}")
    return match.group(1).replace(",", "").strip()


def _to_prompt_and_answer(example: dict) -> dict:
    return {"prompt": get_prompt(example), "ground_truth": get_ground_truth(example)}


def _load_raw(config: GRPOConfig) -> datasets.DatasetDict:
    """dataset_name 是本地目录时读取其中的 train.parquet / test.parquet，否则从 HF Hub 下载。"""
    local_dir = Path(config.dataset_name)
    if local_dir.is_dir():
        return datasets.load_dataset(
            "parquet",
            data_files={
                "train": str(local_dir / "train.parquet"),
                "test": str(local_dir / "test.parquet"),
            },
        )
    return datasets.load_dataset(config.dataset_name, config.dataset_config)


def load_dataset(config: GRPOConfig) -> tuple[datasets.Dataset, datasets.Dataset]:
    """返回 (train_dataset, test_dataset)。train 打乱，test 固定取前 eval_size 条。"""
    raw = _load_raw(config)
    columns = raw["train"].column_names

    train = raw["train"].map(_to_prompt_and_answer, remove_columns=columns)
    train = train.shuffle(seed=config.seed)

    test = raw["test"].map(_to_prompt_and_answer, remove_columns=columns)
    test = test.select(range(min(config.eval_size, len(test))))
    return train, test
