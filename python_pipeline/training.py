"""Class-weighted BERT fine-tuning orchestration from the notebook."""

from __future__ import annotations

import inspect
import tempfile
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report
from sklearn.utils.class_weight import compute_class_weight

from .config import (
    DEFAULT_EPOCHS,
    DEFAULT_MAX_LENGTH,
    DEFAULT_MODEL_NAME,
    DEFAULT_RANDOM_STATE,
    DEFAULT_TEST_SIZE,
    EVAL_BATCH_SIZE,
    LOGGING_STEPS,
    TRAIN_BATCH_SIZE,
    WARMUP_STEPS,
    WEIGHT_DECAY,
)
from .labeling import prepare_training_frame
from .metrics import compute_metrics
from .tokenization import load_tokenizer, prepare_datasets, split_dataframe


def compute_balanced_class_weights(
    label_ids: Any,
    num_labels: int,
) -> tuple[Any, dict[int, float]]:
    """Compute sklearn balanced weights and return a torch tensor + dict."""
    try:
        import torch
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("torch is required for class weights: pip install torch") from exc

    labels = np.asarray(label_ids, dtype=int)
    classes = np.unique(labels)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=labels)
    full_weights = np.zeros(num_labels, dtype=np.float32)
    for class_id, weight in zip(classes, weights):
        full_weights[int(class_id)] = float(weight)
    tensor = torch.tensor(full_weights, dtype=torch.float32)
    weight_dict = {int(class_id): float(weight) for class_id, weight in zip(classes, weights)}
    return tensor, weight_dict


def _build_training_arguments(
    output_dir: Path,
    *,
    epochs: int = DEFAULT_EPOCHS,
):
    """Build TrainingArguments across old/new transformers keyword names."""
    try:
        from transformers import TrainingArguments
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "transformers is required for BERT training: pip install transformers"
        ) from exc

    output_dir.mkdir(parents=True, exist_ok=True)
    logging_dir = output_dir / "logs"
    logging_dir.mkdir(parents=True, exist_ok=True)

    params = inspect.signature(TrainingArguments.__init__).parameters
    strategy_name = "evaluation_strategy" if "evaluation_strategy" in params else "eval_strategy"
    kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "num_train_epochs": epochs,
        "per_device_train_batch_size": TRAIN_BATCH_SIZE,
        "per_device_eval_batch_size": EVAL_BATCH_SIZE,
        "warmup_steps": WARMUP_STEPS,
        "weight_decay": WEIGHT_DECAY,
        "logging_dir": str(logging_dir),
        "logging_steps": LOGGING_STEPS,
        strategy_name: "epoch",
        "save_strategy": "epoch",
        "report_to": "none",
    }
    # Some transformers versions renamed or removed individual optional flags.
    supported = {key: value for key, value in kwargs.items() if key in params}
    return TrainingArguments(**supported)


def _build_weighted_trainer(
    model: Any,
    args: Any,
    train_dataset: Any,
    eval_dataset: Any,
    class_weights_tensor: Any,
):
    """Create a Trainer subclass using the notebook's weighted CrossEntropyLoss."""
    try:
        import torch.nn as nn
        from transformers import Trainer
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "torch and transformers are required for the weighted Trainer."
        ) from exc

    class WeightedLossTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels = inputs.get("labels")
            outputs = model(**inputs)
            logits = outputs.get("logits")
            loss_fct = nn.CrossEntropyLoss(weight=class_weights_tensor)
            loss = loss_fct(logits.view(-1, logits.shape[-1]), labels.view(-1))
            if return_outputs:
                return loss, outputs
            return loss

        def compute_metrics(self, eval_pred):
            return compute_metrics(eval_pred)

    return WeightedLossTrainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        compute_metrics=compute_metrics,
    )


def train_medical_bert(
    *,
    data_dir: Optional[Union[str, Path]] = None,
    model_name: str = DEFAULT_MODEL_NAME,
    epochs: int = DEFAULT_EPOCHS,
    test_size: float = DEFAULT_TEST_SIZE,
    random_state: int = DEFAULT_RANDOM_STATE,
    max_length: int = DEFAULT_MAX_LENGTH,
    output_dir: Optional[Union[str, Path]] = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run the full notebook workflow: label, split, tokenize, weight, train, evaluate."""
    try:
        import torch
        from transformers import BertForSequenceClassification
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "torch and transformers are required for BERT training: "
            "pip install torch transformers"
        ) from exc

    frame, label_map = prepare_training_frame(data_dir)
    if frame.empty:
        raise ValueError("No documents were loaded; cannot train BERT.")
    if len(frame) < 2:
        raise ValueError("At least two documents are required for a train/validation split.")

    tokenizer = load_tokenizer(model_name)
    train_df, val_df = split_dataframe(
        frame,
        test_size=test_size,
        random_state=random_state,
    )
    train_dataset, val_dataset, _, _ = prepare_datasets(
        train_df,
        val_df,
        tokenizer,
        max_length=max_length,
    )

    num_labels = len(label_map)
    class_weights_tensor, class_weight_dict = compute_balanced_class_weights(
        frame["label_id"], num_labels
    )
    if verbose:
        print(f"Loaded {len(frame)} documents with {num_labels} labels.")
        print("Label distribution:")
        print(frame["label"].value_counts().to_string())
        print(f"Train/validation sizes: {len(train_df)}/{len(val_df)}")
        print(f"Class weights: {class_weight_dict}")

    model = BertForSequenceClassification.from_pretrained(
        model_name, num_labels=num_labels
    )
    # The notebook used single-label CrossEntropyLoss; ensure the config matches.
    if getattr(model, "config", None) is not None:
        model.config.problem_type = "single_label_classification"

    temporary_output: Optional[tempfile.TemporaryDirectory] = None
    if output_dir is not None:
        resolved_output_dir = Path(output_dir)
    else:
        temporary_output = tempfile.TemporaryDirectory(prefix="medical_bert_")
        resolved_output_dir = Path(temporary_output.name)

    try:
        training_args = _build_training_arguments(resolved_output_dir, epochs=epochs)
        trainer = _build_weighted_trainer(
            model,
            training_args,
            train_dataset,
            val_dataset,
            class_weights_tensor,
        )

        train_result = trainer.train()
        eval_results = trainer.evaluate()
        prediction_output = trainer.predict(val_dataset)
        predicted_ids = np.argmax(prediction_output.predictions, axis=-1)
        true_ids = np.asarray(val_df["label_id"].to_numpy(), dtype=int)
        target_names = list(label_map.keys())
        present_labels = sorted(set(true_ids.tolist()) | set(predicted_ids.tolist()))
        present_names = [target_names[i] for i in present_labels if 0 <= i < len(target_names)]
        report = classification_report(
            true_ids,
            predicted_ids,
            labels=present_labels,
            target_names=present_names,
            zero_division=0,
        )
        if verbose:
            print(f"Training loss: {train_result.training_loss}")
            print(f"Evaluation results: {eval_results}")
            print("\nValidation classification report:")
            print(report)

        return {
            "label_map": label_map,
            "train_size": len(train_df),
            "validation_size": len(val_df),
            "class_weights": class_weight_dict,
            "training_loss": float(getattr(train_result, "training_loss", float("nan"))),
            "eval_results": eval_results,
            "classification_report": report,
            "trainer": trainer,
            "tokenizer": tokenizer,
            "val_df": val_df,
            "output_dir": str(Path(output_dir)) if output_dir is not None else None,
            "temporary_output_used": temporary_output is not None,
        }
    finally:
        if temporary_output is not None:
            temporary_output.cleanup()
