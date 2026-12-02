import re
from pathlib import Path

from transformers import AutoTokenizer, PreTrainedTokenizerBase

def clean_text(text: str) -> str:
    """Basic cleaning (used for rule-based heuristics). The underlying RoBERTa tokenizer handles most of this."""
    text = re.sub(r'\s+', ' ', text.strip())
    text = re.sub(r'[^a-zA-Z0-9\s\.,!?]', '', text)
    return text.lower()

def get_tokenizer(model_name: str | Path = "roberta-base") -> PreTrainedTokenizerBase:
    return AutoTokenizer.from_pretrained(model_name, use_fast=True)