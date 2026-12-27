"""Modular Python translation of ``Assignment.ipynb``.

The notebook reads JSON medical documents, assigns one of thirteen infertility
specialty labels with keyword rules, cleans the text, and fine-tunes BERT with
class-weighted cross-entropy.  The package separates data loading, labeling,
tokenization, class-weight training, metrics, and the CLI pipeline.
"""

__all__ = [
    "config",
    "data_loading",
    "labeling",
    "metrics",
    "tokenization",
    "training",
    "pipeline",
]
