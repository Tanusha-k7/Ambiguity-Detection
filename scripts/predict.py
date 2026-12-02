import argparse
import sys
from pathlib import Path

import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model import LABEL_MAP, AmbiguityRoBERTa
from src.utils import rule_based_ambiguity


def main():
    parser = argparse.ArgumentParser(
        description="Predict ambiguity in SRS requirement text"
    )
    parser.add_argument("--text", type=str, help="Single requirement text")
    parser.add_argument("--file", type=str, help="CSV file with a 'text' column")
    parser.add_argument(
        "--model_path",
        type=str,
        default="models/roberta-ambiguity-final",
    )
    args = parser.parse_args()
    if bool(args.text) == bool(args.file):
        parser.error("Provide exactly one of --text or --file.")

    model_path = Path(args.model_path)
    if not model_path.is_absolute():
        model_path = PROJECT_ROOT / model_path
    model_obj = AmbiguityRoBERTa(model_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_obj.model.to(device)
    model_obj.model.eval()

    id_to_label = {label_id: label for label, label_id in LABEL_MAP.items()}

    def predict_one(text: str):
        rule_label, rule_flags = rule_based_ambiguity(text)
        inputs = model_obj.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=128,
        ).to(device)
        with torch.inference_mode():
            logits = model_obj.model(**inputs).logits

        probabilities = torch.softmax(logits, dim=-1).squeeze(0).cpu().tolist()
        prediction_id = int(logits.argmax(dim=-1).item())
        return {
            "text": text,
            "rule_class": rule_label,
            "rule_flags": rule_flags,
            "model_pred": id_to_label[prediction_id],
            "model_conf": probabilities[prediction_id],
            "all_probs": {
                id_to_label[index]: probability
                for index, probability in enumerate(probabilities)
            },
        }

    if args.text:
        result = predict_one(args.text)
        print(f"Text: {result['text']}")
        print(f"Rule-Based Prediction: {result['rule_class']}")
        print(f"Rule Flags: {result['rule_flags']}")
        print(
            f"Model-Based Prediction: {result['model_pred']} "
            f"(Confidence: {result['model_conf']:.2f})"
        )
        print("Model Probability Distribution:")
        for label, probability in sorted(
            result["all_probs"].items(),
            key=lambda item: -item[1],
        ):
            print(f"  {label}: {probability:.2f}")
    else:
        df = pd.read_csv(args.file)
        if "text" not in df.columns:
            raise ValueError(f"{args.file} must contain a 'text' column.")
        results = df["text"].astype(str).apply(predict_one).apply(pd.Series)
        df = pd.concat([df, results.drop(columns=["text"])], axis=1)
        output_path = Path("predictions.csv")
        df.to_csv(output_path, index=False)
        print(f"Predictions saved to {output_path} ({len(df)} rows)")


if __name__ == "__main__":
    main()
