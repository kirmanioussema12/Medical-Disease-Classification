"""Command-line pipeline for the medical disease classification notebook."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

if __package__ in (None, ""):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from python_pipeline.config import (
        DEFAULT_DATA_DIR,
        DEFAULT_EPOCHS,
        DEFAULT_MODEL_NAME,
        DEFAULT_RANDOM_STATE,
        DEFAULT_TEST_SIZE,
    )
    from python_pipeline.labeling import label_distribution, prepare_training_frame
    from python_pipeline.training import train_medical_bert
else:
    from .config import (
        DEFAULT_DATA_DIR,
        DEFAULT_EPOCHS,
        DEFAULT_MODEL_NAME,
        DEFAULT_RANDOM_STATE,
        DEFAULT_TEST_SIZE,
    )
    from .labeling import label_distribution, prepare_training_frame
    from .training import train_medical_bert


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Load and keyword-label medical JSON documents, then fine-tune "
            "class-weighted BERT as in Assignment.ipynb."
        )
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--test-size", type=float, default=DEFAULT_TEST_SIZE)
    parser.add_argument("--random-state", type=int, default=DEFAULT_RANDOM_STATE)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Optional NEW directory for training outputs/checkpoints. When "
            "omitted, training uses a temporary directory that is removed on exit."
        ),
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Only load, label, and clean JSON documents; do not train BERT.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.prepare_only:
            frame, label_map = prepare_training_frame(args.data_dir)
            print(f"Loaded documents: {len(frame)}")
            print(f"Label map: {label_map}")
            print("Label distribution:")
            print(label_distribution(frame).to_string())
            print("\nFirst cleaned row:")
            print(frame[["title", "abstract", "label", "label_id"]].head(1).to_string(index=False))
            return 0

        results = train_medical_bert(
            data_dir=args.data_dir,
            model_name=args.model_name,
            epochs=args.epochs,
            test_size=args.test_size,
            random_state=args.random_state,
            output_dir=args.output_dir,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}")
        return 1

    if results.get("output_dir"):
        print(f"\nFinished BERT training. Outputs written under {results['output_dir']}")
    else:
        print(
            "\nFinished BERT training. No --output-dir was given, so temporary "
            "checkpoint files were removed."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
