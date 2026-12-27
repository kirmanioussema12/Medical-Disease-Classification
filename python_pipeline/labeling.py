"""Keyword labeling, text cleaning, and label encoding from the notebook."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Optional, Union

import pandas as pd

from .config import ALL_LABELS, DEFAULT_DATA_DIR
from .data_loading import load_documents


def _as_keyword_text(keywords: Any) -> str:
    if isinstance(keywords, str):
        return keywords.lower()
    try:
        return " ".join(str(keyword) for keyword in keywords).lower()
    except TypeError:
        return str(keywords).lower()


def assign_label(row: Any) -> str:
    """Apply the notebook's ordered keyword rules to one document row.

    ``row`` may be a mapping/Series with ``keywords`` and ``abstract`` fields
    (which is how ``DataFrame.apply`` calls it) or the same attributes on a
    simple object.  The rule order and substring checks mirror cell 8.
    """
    if isinstance(row, dict):
        keywords_raw = row.get("keywords", [])
        abstract_raw = row.get("abstract", "")
    else:
        keywords_raw = getattr(row, "keywords", row.get("keywords", []) if hasattr(row, "get") else [])
        abstract_raw = getattr(row, "abstract", row.get("abstract", "") if hasattr(row, "get") else "")

    keywords = _as_keyword_text(keywords_raw)
    abstract = str(abstract_raw or "").lower()

    if "sperm" in keywords or "spermatozoa" in abstract or "semen analysis" in abstract:
        return "Male Factor Infertility"
    if (
        "hormone" in keywords
        or "hormonal" in abstract
        or "endocrine" in keywords
        or "hormone therapy" in abstract
    ):
        return "Endocrine Disorders"
    if "ovary" in keywords or "ovarian" in abstract or "pcos" in keywords or "follicular" in abstract:
        return "Ovarian Dysfunction"
    if "hpg axis" in keywords or "hypothalamic" in abstract or "gonadotropin" in abstract:
        return "Hypothalamic-Pituitary-Gonadal (HPG) Axis Disorders"
    if "uterus" in keywords or "tubal" in abstract or "fallopian" in abstract or "uterine" in abstract:
        return "Uterine and Tubal Factors"
    if "unexplained infertility" in keywords or "idiopathic" in abstract:
        return "Unexplained Infertility"
    if "pregnancy" in keywords or "pregnancy" in abstract:
        return "Pregnancy Complications"
    if "treatment" in keywords or "ivf" in keywords or "icsi" in keywords or "art" in abstract:
        return "Assisted Reproductive Technologies (ART)"
    if "endometriosis" in keywords or "endometriosis" in abstract:
        return "Endometriosis"
    if "adenomyosis" in keywords or "adenomyosis" in abstract:
        return "Adenomyosis"
    if "neonatal" in keywords or "birth weight" in abstract:
        return "Neonatal Outcomes"
    if "guidelines" in keywords or "protocol" in abstract:
        return "Clinical Guidelines"
    return "Other"


def clean_text(text: Any) -> str:
    """Collapse whitespace and remove punctuation/non-word characters."""
    cleaned = re.sub(r"\s+", " ", str(text or ""))
    cleaned = re.sub(r"[^\w\s]", "", cleaned)
    return cleaned.strip()


def add_labels(frame: pd.DataFrame) -> pd.DataFrame:
    """Add the notebook's ``label`` column using :func:`assign_label`."""
    result = frame.copy()
    result["label"] = result.apply(assign_label, axis=1)
    return result


def clean_documents(frame: pd.DataFrame) -> pd.DataFrame:
    """Clean ``abstract`` and ``body_text`` columns as in cell 10."""
    result = frame.copy()
    for column in ("abstract", "body_text"):
        if column in result.columns:
            result[column] = result[column].apply(clean_text)
    return result


def build_label_map(labels: Any) -> dict[str, int]:
    """Build a deterministic label->integer mapping covering present labels."""
    unique_labels = sorted(set(str(label) for label in labels))
    # Keep the notebook's label order for labels that are present.
    ordered = [label for label in ALL_LABELS if label in unique_labels]
    ordered.extend(label for label in unique_labels if label not in ordered)
    return {label: index for index, label in enumerate(ordered)}


def encode_labels(
    frame: pd.DataFrame,
    *,
    label_map: Optional[dict[str, int]] = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Add ``label_id`` using ``label_map`` (or a map built from this frame)."""
    result = frame.copy()
    mapping = label_map if label_map is not None else build_label_map(result["label"])
    unknown = sorted(set(result["label"]).difference(mapping))
    if unknown:
        raise ValueError(f"Labels not present in label_map: {unknown}")
    result["label_id"] = result["label"].map(mapping).astype(int)
    return result, mapping


def label_distribution(frame: pd.DataFrame) -> pd.Series:
    """Return counts per human-readable label."""
    return frame["label"].value_counts()


def prepare_training_frame(
    data_dir: Optional[Union[str, Path]] = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Run the notebook's load -> label -> clean -> encode sequence."""
    raw = load_documents(data_dir if data_dir is not None else DEFAULT_DATA_DIR)
    labeled = add_labels(raw)
    cleaned = clean_documents(labeled)
    encoded, label_map = encode_labels(cleaned)
    return encoded, label_map
