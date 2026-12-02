import argparse
import gc
import inspect
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as functional
from datasets import Dataset
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedGroupKFold
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import ORIGINAL_LABEL_MAP, load_data
from src.model import ID2LABEL, LABEL_MAP

NUM_LABELS = len(ID2LABEL)
CLASS_IDS = list(ID2LABEL)
MAX_LENGTH = 128


def prepare_frame(data_path: Path) -> pd.DataFrame:
    frame = load_data(data_path)
    frame["category"] = frame["label"].map(ORIGINAL_LABEL_MAP)
    if frame["category"].isna().any():
        raise ValueError("An original numeric label has no category mapping.")

    frame["label_id"] = frame["category"].map(LABEL_MAP)
    if frame["label_id"].isna().any():
        raise ValueError("A category has no model label ID.")
    frame["label_id"] = frame["label_id"].astype("int64")

    actual_ids = set(frame["label_id"])
    if actual_ids != set(CLASS_IDS):
        raise ValueError(
            f"Expected all six model label IDs {CLASS_IDS}, found {sorted(actual_ids)}."
        )
    return frame


def create_grouped_splits(frame: pd.DataFrame, seed: int = 42) -> tuple[np.ndarray, ...]:
    labels = frame["label_id"].to_numpy()
    groups = frame["text"].str.casefold().str.split().str.join(" ").to_numpy()

    outer_splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=seed,
    )
    train_validation_indices, test_indices = next(
        outer_splitter.split(frame["text"], labels, groups)
    )

    train_validation = frame.iloc[train_validation_indices]
    inner_groups = groups[train_validation_indices]
    inner_labels = train_validation["label_id"].to_numpy()
    inner_splitter = StratifiedGroupKFold(
        n_splits=4,
        shuffle=True,
        random_state=seed + 1,
    )
    train_relative_indices, validation_relative_indices = next(
        inner_splitter.split(
            train_validation["text"],
            inner_labels,
            inner_groups,
        )
    )
    train_indices = train_validation_indices[train_relative_indices]
    validation_indices = train_validation_indices[validation_relative_indices]

    split_groups = [
        set(groups[train_indices]),
        set(groups[validation_indices]),
        set(groups[test_indices]),
    ]
    if (
        split_groups[0] & split_groups[1]
        or split_groups[0] & split_groups[2]
        or split_groups[1] & split_groups[2]
    ):
        raise ValueError("Normalized duplicate sentences overlap across data splits.")

    for split_name, indices in (
        ("training", train_indices),
        ("validation", validation_indices),
        ("test", test_indices),
    ):
        actual_ids = set(frame.iloc[indices]["label_id"])
        if actual_ids != set(CLASS_IDS):
            raise ValueError(
                f"The {split_name} split does not contain all six labels: "
                f"{sorted(actual_ids)}."
            )

    return train_indices, validation_indices, test_indices


def calculate_class_weights(training_labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    counts = np.bincount(training_labels, minlength=NUM_LABELS)
    if np.any(counts == 0):
        raise ValueError("Cannot calculate class weights: a training class is empty.")
    weights = len(training_labels) / (NUM_LABELS * counts.astype(np.float64))
    return counts, weights.astype(np.float32)


def prepare_output_directory(output_dir: Path, manifest: dict) -> None:
    manifest_path = output_dir / "split_manifest.json"
    if output_dir.exists():
        existing_entries = list(output_dir.iterdir())
        if existing_entries:
            allowed_names = {
                manifest_path.name,
                "training.log",
                "original_baseline_confusion_matrix.csv",
                "original_baseline_predictions.csv",
                "original_baseline_report.json",
            }
            unexpected_entries = [
                entry for entry in existing_entries if entry.name not in allowed_names
            ]
            if unexpected_entries or not manifest_path.is_file():
                raise FileExistsError(
                    f"Output directory contains files; refusing to overwrite it: {output_dir}"
                )
            with manifest_path.open("r", encoding="utf-8") as file:
                if json.load(file) != manifest:
                    raise FileExistsError(
                        f"Output directory has a different split manifest: {output_dir}"
                    )
        else:
            output_dir.mkdir(parents=True, exist_ok=True)
    else:
        output_dir.mkdir(parents=True, exist_ok=True)

    if not manifest_path.exists():
        with manifest_path.open("w", encoding="utf-8") as file:
            json.dump(manifest, file, ensure_ascii=False, indent=2)


def compute_classification_metrics(predictions, labels) -> dict[str, float]:
    if isinstance(predictions, tuple):
        predictions = predictions[0]
    predicted_ids = np.asarray(predictions).argmax(axis=-1)
    true_ids = np.asarray(labels)

    precision, recall, f1, _ = precision_recall_fscore_support(
        true_ids,
        predicted_ids,
        labels=CLASS_IDS,
        zero_division=0,
    )
    metrics = {
        "accuracy": float(accuracy_score(true_ids, predicted_ids)),
        "f1_macro": float(
            precision_recall_fscore_support(
                true_ids,
                predicted_ids,
                labels=CLASS_IDS,
                average="macro",
                zero_division=0,
            )[2]
        ),
    }

    for index, label_id in enumerate(CLASS_IDS):
        metrics[f"class_{label_id}_precision"] = float(precision[index])
        metrics[f"class_{label_id}_recall"] = float(recall[index])
        metrics[f"class_{label_id}_f1"] = float(f1[index])

    matrix = confusion_matrix(true_ids, predicted_ids, labels=CLASS_IDS)
    for row_index, actual_id in enumerate(CLASS_IDS):
        for column_index, predicted_id in enumerate(CLASS_IDS):
            metrics[f"cm_true_{actual_id}_pred_{predicted_id}"] = int(
                matrix[row_index, column_index]
            )
    return metrics


class ClassWeightedTrainer(Trainer):
    def __init__(self, *args, class_weights: torch.Tensor, **kwargs):
        self.class_weights = class_weights
        super().__init__(*args, **kwargs)

    def compute_loss(
        self,
        model,
        inputs,
        return_outputs=False,
        num_items_in_batch=None,
    ):
        model_inputs = dict(inputs)
        labels = model_inputs.pop("labels", None)
        if labels is None:
            labels = model_inputs.pop("label", None)
        if labels is None:
            raise ValueError("Training batch is missing its class labels.")

        outputs = model(**model_inputs)
        loss = functional.cross_entropy(
            outputs.logits.reshape(-1, NUM_LABELS),
            labels.reshape(-1),
            weight=self.class_weights.to(outputs.logits.device),
        )
        return (loss, outputs) if return_outputs else loss


def make_dataset(frame: pd.DataFrame, tokenizer) -> Dataset:
    source = Dataset.from_pandas(
        frame[["text", "label_id"]].rename(columns={"label_id": "label"}),
        preserve_index=False,
    )

    def tokenize_batch(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=MAX_LENGTH,
        )

    return source.map(tokenize_batch, batched=True, remove_columns=["text"])


def validate_label_mapping(config, model_path: Path) -> None:
    configured = {
        int(label_id): label_name
        for label_id, label_name in config.id2label.items()
    }
    if configured != ID2LABEL or config.num_labels != NUM_LABELS:
        raise ValueError(
            f"Model label mapping at {model_path} does not match the six-class "
            "training mapping."
        )


def report_predictions(
    name: str,
    texts: list[str],
    true_ids: np.ndarray,
    predicted_ids: np.ndarray,
) -> tuple[dict, np.ndarray]:
    report_text = classification_report(
        true_ids,
        predicted_ids,
        labels=CLASS_IDS,
        target_names=[ID2LABEL[label_id] for label_id in CLASS_IDS],
        zero_division=0,
        digits=4,
    )
    report_data = classification_report(
        true_ids,
        predicted_ids,
        labels=CLASS_IDS,
        target_names=[ID2LABEL[label_id] for label_id in CLASS_IDS],
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(true_ids, predicted_ids, labels=CLASS_IDS)
    print(f"\n{name} classification report:")
    print(report_text)
    print(f"{name} confusion matrix (rows=true, columns=predicted):")
    print(
        pd.DataFrame(
            matrix,
            index=[ID2LABEL[label_id] for label_id in CLASS_IDS],
            columns=[ID2LABEL[label_id] for label_id in CLASS_IDS],
        ).to_string()
    )
    return report_data, matrix


def save_evaluation(
    output_dir: Path,
    prefix: str,
    texts: list[str],
    true_ids: np.ndarray,
    predicted_ids: np.ndarray,
    predicted_confidence: np.ndarray,
    split_description: str,
) -> dict:
    report, matrix = report_predictions(
        prefix,
        texts,
        true_ids,
        predicted_ids,
    )
    labels = [ID2LABEL[label_id] for label_id in CLASS_IDS]
    pd.DataFrame(matrix, index=labels, columns=labels).to_csv(
        output_dir / f"{prefix.lower()}_confusion_matrix.csv",
        index_label="actual",
    )

    prediction_frame = pd.DataFrame(
        {
            "text": texts,
            "actual_label": [ID2LABEL[label_id] for label_id in true_ids],
            "predicted_label": [ID2LABEL[label_id] for label_id in predicted_ids],
            "correct": true_ids == predicted_ids,
            "predicted_class_confidence": predicted_confidence,
        }
    )
    prediction_frame.to_csv(
        output_dir / f"{prefix.lower()}_predictions.csv",
        index=False,
        encoding="utf-8",
    )

    correct_examples = {}
    for label_id in CLASS_IDS:
        class_name = ID2LABEL[label_id]
        examples = prediction_frame[
            (prediction_frame["actual_label"] == class_name)
            & (prediction_frame["predicted_label"] == class_name)
        ].head(3)
        correct_examples[class_name] = examples[
            ["text", "predicted_class_confidence"]
        ].to_dict(orient="records")

    with (output_dir / f"{prefix.lower()}_report.json").open(
        "w", encoding="utf-8"
    ) as report_file:
        json.dump(
            {
                "split": split_description,
                "classification_report": report,
                "test_rows": len(texts),
                "correct_examples_by_class": correct_examples,
            },
            report_file,
            ensure_ascii=False,
            indent=2,
        )
    return report


def predict_checkpoint(
    model_path: Path,
    frame: pd.DataFrame,
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    if not model_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {model_path}")

    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(model_path),
        local_files_only=True,
    )
    validate_label_mapping(model.config, model_path)
    model.to(device)
    model.eval()

    predicted_ids = []
    predicted_confidence = []
    texts = frame["text"].tolist()
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch = tokenizer(
                texts[start : start + batch_size],
                return_tensors="pt",
                truncation=True,
                max_length=MAX_LENGTH,
                padding=True,
            )
            batch = {key: value.to(device) for key, value in batch.items()}
            logits = model(**batch).logits
            probabilities = torch.softmax(logits, dim=-1)
            confidences, ids = probabilities.max(dim=-1)
            predicted_ids.extend(ids.cpu().tolist())
            predicted_confidence.extend(confidences.cpu().tolist())

    del model, tokenizer
    gc.collect()
    return np.asarray(predicted_ids), np.asarray(predicted_confidence)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and evaluate a class-weighted six-class RoBERTa model."
    )
    parser.add_argument("--data", default="data/dataset.csv")
    parser.add_argument("--init-model", default="roberta-base")
    parser.add_argument(
        "--baseline-model",
        default="backend/models/roberta-ambiguity-final",
    )
    parser.add_argument(
        "--output-dir",
        default="backend/models/roberta-ambiguity-classweighted",
    )
    parser.add_argument("--epochs", type=float, default=4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.is_absolute():
        data_path = PROJECT_ROOT / data_path
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    baseline_path = Path(args.baseline_model)
    if not baseline_path.is_absolute():
        baseline_path = PROJECT_ROOT / baseline_path

    set_seed(args.seed)
    if not torch.cuda.is_available():
        torch.set_num_threads(max(1, min(10, torch.get_num_threads())))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    frame = prepare_frame(data_path)
    train_indices, validation_indices, test_indices = create_grouped_splits(
        frame,
        seed=args.seed,
    )
    train_frame = frame.iloc[train_indices].reset_index(drop=True)
    validation_frame = frame.iloc[validation_indices].reset_index(drop=True)
    test_frame = frame.iloc[test_indices].reset_index(drop=True)
    train_labels = train_frame["label_id"].to_numpy()
    training_counts, class_weights = calculate_class_weights(train_labels)

    print(f"Training device: {device}")
    print(f"Training rows: {len(train_frame)}")
    print(f"Validation rows: {len(validation_frame)}")
    print(f"Reconstructed held-out test rows: {len(test_frame)}")
    print("Training-only class counts and inverse-frequency weights:")
    for label_id in CLASS_IDS:
        print(
            f"  {ID2LABEL[label_id]}: count={training_counts[label_id]}, "
            f"weight={class_weights[label_id]:.6f}"
        )

    split_description = (
        "Reconstructed 60/20/20 stratified-group split; normalized duplicate "
        "sentences are kept in one partition. The original historical test split "
        "was not present in the repository."
    )
    split_manifest = {
        "split": split_description,
        "seed": args.seed,
        "training_indices": train_indices.tolist(),
        "validation_indices": validation_indices.tolist(),
        "test_indices": test_indices.tolist(),
        "training_class_counts": {
            ID2LABEL[label_id]: int(training_counts[label_id])
            for label_id in CLASS_IDS
        },
        "training_only_class_weights": {
            ID2LABEL[label_id]: float(class_weights[label_id])
            for label_id in CLASS_IDS
        },
    }
    prepare_output_directory(output_dir, split_manifest)

    if baseline_path.exists():
        baseline_ids, baseline_confidence = predict_checkpoint(
            baseline_path,
            test_frame,
            args.eval_batch_size,
            device,
        )
        save_evaluation(
            output_dir,
            "original_baseline",
            test_frame["text"].tolist(),
            test_frame["label_id"].to_numpy(),
            baseline_ids,
            baseline_confidence,
            f"{split_description} Original checkpoint exposure to these rows is unknown.",
        )
    else:
        print(f"Original baseline skipped; model path is absent: {baseline_path}")

    print(f"\nLoading training initialization: {args.init_model}")
    tokenizer = AutoTokenizer.from_pretrained(args.init_model)
    config = AutoConfig.from_pretrained(
        args.init_model,
        num_labels=NUM_LABELS,
        id2label=ID2LABEL,
        label2id=LABEL_MAP,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        args.init_model,
        config=config,
    )
    validate_label_mapping(model.config, Path(args.init_model))

    train_dataset = make_dataset(train_frame, tokenizer)
    validation_dataset = make_dataset(validation_frame, tokenizer)
    test_dataset = make_dataset(test_frame, tokenizer)
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    training_kwargs = {
        "output_dir": str(output_dir / "trainer_checkpoints"),
        "num_train_epochs": args.epochs,
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.eval_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "learning_rate": args.learning_rate,
        "weight_decay": 0.01,
        "warmup_ratio": 0.1,
        "eval_strategy": "epoch",
        "save_strategy": "epoch",
        "load_best_model_at_end": True,
        "metric_for_best_model": "f1_macro",
        "greater_is_better": True,
        "logging_steps": 50,
        "report_to": "none",
        "save_total_limit": 2,
        "fp16": False,
        "gradient_checkpointing": torch.cuda.is_available(),
        "eval_accumulation_steps": 4,
        "dataloader_num_workers": 0,
        "dataloader_pin_memory": torch.cuda.is_available(),
        "seed": args.seed,
        "data_seed": args.seed,
    }
    if "eval_strategy" not in inspect.signature(
        TrainingArguments.__init__
    ).parameters:
        training_kwargs["evaluation_strategy"] = training_kwargs.pop("eval_strategy")
    training_args = TrainingArguments(**training_kwargs)

    trainer_kwargs = {
        "model": model,
        "args": training_args,
        "train_dataset": train_dataset,
        "eval_dataset": validation_dataset,
        "data_collator": data_collator,
        "compute_metrics": compute_classification_metrics,
        "callbacks": [EarlyStoppingCallback(early_stopping_patience=2)],
        "class_weights": torch.tensor(class_weights, dtype=torch.float32),
    }
    trainer_parameter = inspect.signature(Trainer.__init__).parameters
    if "processing_class" in trainer_parameter:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer
    trainer = ClassWeightedTrainer(**trainer_kwargs)

    print("\nStarting class-weighted training.")
    trainer.train()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    validation_logs = [
        log for log in trainer.state.log_history if any(key.startswith("eval_") for key in log)
    ]
    with (output_dir / "validation_history.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(validation_logs, file, ensure_ascii=False, indent=2)

    test_output = trainer.predict(test_dataset, metric_key_prefix="test")
    logits = test_output.predictions
    if isinstance(logits, tuple):
        logits = logits[0]
    predicted_ids = np.asarray(logits).argmax(axis=-1)
    test_probabilities = torch.softmax(torch.as_tensor(logits), dim=-1).numpy()
    predicted_confidence = test_probabilities[
        np.arange(len(predicted_ids)),
        predicted_ids,
    ]
    trained_report = save_evaluation(
        output_dir,
        "weighted_model_test",
        test_frame["text"].tolist(),
        test_frame["label_id"].to_numpy(),
        predicted_ids,
        predicted_confidence,
        split_description,
    )
    print(f"\nBest validation checkpoint: {trainer.state.best_model_checkpoint}")
    print(f"Best validation macro-F1: {trainer.state.best_metric}")
    print(f"Class-weighted test macro-F1: {trained_report['macro avg']['f1-score']:.4f}")
    print(f"Model and evaluation artifacts saved to: {output_dir}")


if __name__ == "__main__":
    main()
