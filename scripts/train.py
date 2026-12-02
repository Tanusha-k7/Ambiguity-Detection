import argparse
import inspect
import sys
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from transformers import (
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
from src.model import ID2LABEL, LABEL_MAP, AmbiguityRoBERTa
from src.utils import compute_metrics


def main():
    parser = argparse.ArgumentParser(
        description="Fine-tune RoBERTa for six-class SRS ambiguity detection"
    )
    parser.add_argument("--data", default="data/dataset.csv")
    parser.add_argument("--epochs", type=float, default=4)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--eval_batch_size", type=int, default=2)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument(
        "--model_dir",
        default="models/roberta-ambiguity-final",
        help="Directory for the final model and tokenizer",
    )
    parser.add_argument(
        "--checkpoint_dir",
        default="models/roberta-ambiguity-checkpoints",
        help="Directory for intermediate Trainer checkpoints",
    )
    args = parser.parse_args()

    set_seed(42)
    data_path = Path(args.data)
    if not data_path.is_absolute():
        data_path = PROJECT_ROOT / data_path
    df = load_data(data_path)

    df["category"] = df["label"].map(ORIGINAL_LABEL_MAP)
    if df["category"].isna().any():
        raise ValueError("An original numeric label has no category mapping.")
    df["label_id"] = df["category"].map(LABEL_MAP)
    if df["label_id"].isna().any():
        raise ValueError("A category has no model label ID.")
    df["label_id"] = df["label_id"].astype("int64")

    expected_ids = set(LABEL_MAP.values())
    actual_ids = set(df["label_id"])
    if actual_ids != expected_ids:
        raise ValueError(
            f"Expected all six model label IDs {sorted(expected_ids)}, "
            f"found {sorted(actual_ids)}."
        )
    print("Class distribution:")
    print(df["category"].value_counts().reindex(LABEL_MAP.keys(), fill_value=0))

    split_groups = df["text"].str.casefold().str.split().str.join(" ")
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    train_indices, val_indices = next(
        splitter.split(df, df["label_id"], groups=split_groups)
    )
    train_df = df.iloc[train_indices][["text", "label_id"]].reset_index(drop=True)
    val_df = df.iloc[val_indices][["text", "label_id"]].reset_index(drop=True)
    train_groups = set(split_groups.iloc[train_indices])
    val_groups = set(split_groups.iloc[val_indices])
    overlap = train_groups.intersection(val_groups)
    if overlap:
        raise ValueError(f"Data leakage detected: {len(overlap)} sentences overlap.")

    train_dataset = Dataset.from_pandas(
        train_df.rename(columns={"label_id": "label"}),
        preserve_index=False,
    )
    val_dataset = Dataset.from_pandas(
        val_df.rename(columns={"label_id": "label"}),
        preserve_index=False,
    )

    model_obj = AmbiguityRoBERTa()
    tokenizer = model_obj.tokenizer

    def tokenize_batch(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=128,
        )

    train_dataset = train_dataset.map(tokenize_batch, batched=True)
    val_dataset = val_dataset.map(tokenize_batch, batched=True)
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    use_cuda = torch.cuda.is_available()
    use_fp16 = use_cuda and torch.cuda.get_device_capability(0)[0] >= 5
    if use_cuda:
        print(
            f"Training device: {torch.cuda.get_device_name(0)} "
            f"(fp16 {'enabled' if use_fp16 else 'disabled'})"
        )
    else:
        print("Training device: CPU (fp16 disabled; training will be slower)")

    training_kwargs = {
        "output_dir": str(PROJECT_ROOT / args.checkpoint_dir),
        "num_train_epochs": args.epochs,
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.eval_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "learning_rate": 2e-5,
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
        "fp16": use_fp16,
        "gradient_checkpointing": use_cuda,
        "eval_accumulation_steps": 2,
        "dataloader_num_workers": 0,
        "dataloader_pin_memory": use_cuda,
    }
    if "eval_strategy" not in inspect.signature(TrainingArguments.__init__).parameters:
        training_kwargs["evaluation_strategy"] = training_kwargs.pop("eval_strategy")
    training_args = TrainingArguments(**training_kwargs)

    trainer_kwargs = {
        "model": model_obj.model,
        "args": training_args,
        "train_dataset": train_dataset,
        "eval_dataset": val_dataset,
        "data_collator": data_collator,
        "compute_metrics": compute_metrics,
        "callbacks": [EarlyStoppingCallback(early_stopping_patience=2)],
    }
    trainer_parameter = inspect.signature(Trainer.__init__).parameters
    if "processing_class" in trainer_parameter:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer
    trainer = Trainer(**trainer_kwargs)

    trainer.train()
    predictions = trainer.predict(val_dataset)
    predicted_ids = predictions.predictions
    if isinstance(predicted_ids, tuple):
        predicted_ids = predicted_ids[0]
    predicted_ids = np.asarray(predicted_ids).argmax(axis=-1)
    true_ids = np.asarray(predictions.label_ids)

    print("\nValidation metrics:")
    print(compute_metrics((predictions.predictions, true_ids)))
    print("\nPer-class validation report:")
    print(
        classification_report(
            true_ids,
            predicted_ids,
            labels=list(ID2LABEL),
            target_names=[ID2LABEL[index] for index in ID2LABEL],
            zero_division=0,
        )
    )
    print("Confusion matrix (rows=true, columns=predicted):")
    print(confusion_matrix(true_ids, predicted_ids, labels=list(ID2LABEL)))

    model_obj.model = trainer.model
    model_path = Path(args.model_dir)
    if not model_path.is_absolute():
        model_path = PROJECT_ROOT / model_path
    model_obj.save(model_path)


if __name__ == "__main__":
    main()
