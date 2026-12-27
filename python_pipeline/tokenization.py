"""Train/validation split, BERT tokenization, and a lazy Torch dataset."""

from __future__ import annotations

from typing import Any, Optional

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import DEFAULT_MAX_LENGTH, DEFAULT_RANDOM_STATE, DEFAULT_TEST_SIZE


def split_dataframe(
    frame: pd.DataFrame,
    *,
    test_size: float = DEFAULT_TEST_SIZE,
    random_state: int = DEFAULT_RANDOM_STATE,
    text_column: str = "abstract",
    label_column: str = "label_id",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split rows into train/validation while keeping indices aligned."""
    train_df, val_df = train_test_split(
        frame,
        test_size=test_size,
        random_state=random_state,
        shuffle=True,
    )
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True)


def load_tokenizer(model_name: str):
    """Load ``BertTokenizer`` lazily so data/label modules do not need transformers."""
    try:
        from transformers import BertTokenizer
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "transformers is required for BERT tokenization: pip install transformers"
        ) from exc
    return BertTokenizer.from_pretrained(model_name)


def tokenize_data(
    texts: Any,
    tokenizer: Any,
    *,
    max_length: int = DEFAULT_MAX_LENGTH,
) -> Any:
    """Tokenize a list/Series of texts with truncation and padding."""
    return tokenizer(
        list(texts),
        truncation=True,
        padding=True,
        max_length=max_length,
    )


def make_torch_dataset(encodings: Any, labels: Any):
    """Create the notebook's ``CustomDataset`` without importing torch eagerly."""
    try:
        import torch
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("torch is required for the BERT dataset: pip install torch") from exc

    label_values = labels.tolist() if hasattr(labels, "tolist") else list(labels)

    class CustomDataset(torch.utils.data.Dataset):
        def __init__(self, dataset_encodings: Any, dataset_labels: list[int]):
            self.encodings = dataset_encodings
            self.labels = dataset_labels

        def __getitem__(self, idx: int) -> dict[str, Any]:
            item = {
                key: torch.tensor(val[idx]) for key, val in self.encodings.items()
            }
            item["labels"] = torch.tensor(int(self.labels[idx]), dtype=torch.long)
            return item

        def __len__(self) -> int:
            return len(self.labels)

    return CustomDataset(encodings, [int(value) for value in label_values])


def prepare_datasets(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    tokenizer: Any,
    *,
    text_column: str = "abstract",
    label_column: str = "label_id",
    max_length: int = DEFAULT_MAX_LENGTH,
) -> tuple[Any, Any, Any, Any]:
    """Tokenize train/validation text and wrap in Torch datasets."""
    train_encodings = tokenize_data(
        train_df[text_column], tokenizer, max_length=max_length
    )
    val_encodings = tokenize_data(
        val_df[text_column], tokenizer, max_length=max_length
    )
    train_dataset = make_torch_dataset(train_encodings, train_df[label_column])
    val_dataset = make_torch_dataset(val_encodings, val_df[label_column])
    return train_dataset, val_dataset, train_encodings, val_encodings
