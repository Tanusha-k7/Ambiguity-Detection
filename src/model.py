from pathlib import Path

from transformers import AutoConfig, AutoModelForSequenceClassification

from .preprocessor import get_tokenizer


LABEL_MAP = {
    "Lexical ambiguity": 0,
    "Syntactic ambiguity": 1,
    "Semantic ambiguity": 2,
    "Syntax ambiguity": 3,
    "Pragmatic ambiguity": 4,
    "Clean": 5,
}
ID2LABEL = {label_id: label for label, label_id in LABEL_MAP.items()}


class AmbiguityRoBERTa:
    def __init__(self, model_name: str | Path = "roberta-base", num_labels: int = 6):
        if num_labels != len(LABEL_MAP):
            raise ValueError(f"Expected {len(LABEL_MAP)} labels, got {num_labels}.")

        self.tokenizer = get_tokenizer(model_name)
        config = AutoConfig.from_pretrained(
            model_name,
            num_labels=num_labels,
            id2label=ID2LABEL,
            label2id=LABEL_MAP,
        )
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            config=config,
        )

    def save(self, path: str | Path):
        output_path = Path(path)
        output_path.mkdir(parents=True, exist_ok=True)
        self.model.config.id2label = ID2LABEL
        self.model.config.label2id = LABEL_MAP
        self.model.save_pretrained(output_path)
        self.tokenizer.save_pretrained(output_path)
        print(f"Model saved to {output_path}")
