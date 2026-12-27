"""Configuration for the medical-disease BERT classification pipeline."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = REPO_ROOT / "sample_data"
DEFAULT_MODEL_NAME = "bert-base-uncased"
DEFAULT_MAX_LENGTH = 512
DEFAULT_TEST_SIZE = 0.2
DEFAULT_RANDOM_STATE = 42
DEFAULT_EPOCHS = 3
TRAIN_BATCH_SIZE = 16
EVAL_BATCH_SIZE = 64
WARMUP_STEPS = 500
WEIGHT_DECAY = 0.01
LOGGING_STEPS = 10

# Rule order from Assignement notebook cell 8.
ALL_LABELS = (
    "Male Factor Infertility",
    "Endocrine Disorders",
    "Ovarian Dysfunction",
    "Hypothalamic-Pituitary-Gonadal (HPG) Axis Disorders",
    "Uterine and Tubal Factors",
    "Unexplained Infertility",
    "Pregnancy Complications",
    "Assisted Reproductive Technologies (ART)",
    "Endometriosis",
    "Adenomyosis",
    "Neonatal Outcomes",
    "Clinical Guidelines",
    "Other",
)
