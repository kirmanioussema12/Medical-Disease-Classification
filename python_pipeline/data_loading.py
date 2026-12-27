"""Load paper JSON documents into the notebook's four-column DataFrame."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional, Union

import pandas as pd

from .config import DEFAULT_DATA_DIR


def _keywords_from_content(content: dict[str, Any]) -> list[str]:
    pdf_parse = content.get("pdf_parse")
    if isinstance(pdf_parse, dict):
        keywords = pdf_parse.get("keywords", [])
    else:
        keywords = []
    if keywords is None:
        return []
    if isinstance(keywords, str):
        return [keywords]
    if isinstance(keywords, (list, tuple)):
        return [str(keyword) for keyword in keywords]
    return [str(keywords)]


def load_documents(
    data_dir: Optional[Union[str, Path]] = None,
) -> pd.DataFrame:
    """Read every ``*.json`` document in ``data_dir`` into a DataFrame.

    The repository does not include the ``sample_data`` JSON corpus; place the
    files there or pass ``--data-dir /path/to/json/files``.
    """
    directory = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
    if not directory.exists() or not directory.is_dir():
        raise FileNotFoundError(
            f"Could not find data directory {directory}. Place the JSON files "
            "in sample_data/ or pass --data-dir /path/to/directory."
        )

    json_files = sorted(
        path for path in directory.iterdir() if path.is_file() and path.suffix.lower() == ".json"
    )
    if not json_files:
        raise FileNotFoundError(f"No .json files found in {directory}.")

    records: list[dict[str, Any]] = []
    for path in json_files:
        with path.open("r", encoding="utf-8") as handle:
            content = json.load(handle)
        if not isinstance(content, dict):
            continue

        title = content.get("title", "")
        abstract = content.get("abstract", "")
        body_entries = content.get("body_text", [])
        if not isinstance(body_entries, list):
            body_entries = []
        body_text = " ".join(
            str(entry["text"])
            for entry in body_entries
            if isinstance(entry, dict) and "text" in entry
        )
        records.append(
            {
                "title": str(title),
                "abstract": str(abstract),
                "body_text": body_text,
                "keywords": _keywords_from_content(content),
            }
        )

    if not records:
        raise ValueError(f"No dictionary JSON documents were found in {directory}.")
    return pd.DataFrame(records, columns=["title", "abstract", "body_text", "keywords"])
