"""Weighted classification metrics used by the Hugging Face Trainer."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


def compute_metrics(eval_pred: Any) -> dict[str, float]:
    """Compute accuracy and weighted precision/recall/F1 from ``(logits, labels)``."""
    logits, labels = eval_pred
    logits_array = np.asarray(logits)
    labels_array = np.asarray(labels)
    predictions = np.argmax(logits_array, axis=-1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels_array, predictions, average="weighted", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(labels_array, predictions)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }
