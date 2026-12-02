import re

import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


VAGUE_WORDS = [
    "adequate", "appropriate", "fast", "flexible", "high", "large",
    "maximize", "minimize", "optimal", "quick", "recent", "robust",
    "simple", "small", "sufficient", "user-friendly", "various",
    "several", "many", "easy", "efficient", "modern", "normal",
]
MODAL_VERBS = [
    "may", "might", "could", "should", "shall", "must", "will", "would", "can",
]
PRONOUNS = [
    "it", "they", "them", "this", "that", "these", "those", "its", "their",
]


def rule_based_ambiguity(text: str) -> tuple[str, list[str]]:
    """Return a primary class and heuristic flags for one requirement."""
    sentence = text.lower()
    flags = []

    found_vague = [word for word in VAGUE_WORDS if re.search(rf"\b{word}\b", sentence)]
    if found_vague:
        flags.append(f"Vague quantifier(s): *{', '.join(found_vague)}*")

    found_modals = [word for word in MODAL_VERBS if re.search(rf"\b{word}\b", sentence)]
    if found_modals:
        weak_modals = {"may", "might", "could", "should"}
        if any(word in weak_modals for word in found_modals):
            flags.append(f"Ambiguous/weak modal verb(s): *{', '.join(found_modals)}*")
        else:
            flags.append(f"Modal verb(s) detected: *{', '.join(found_modals)}*")

    found_pronouns = [word for word in PRONOUNS if re.search(rf"\b{word}\b", sentence)]
    if found_pronouns:
        flags.append(f"Unclear pronoun reference(s): *{', '.join(found_pronouns)}*")

    passive_pattern = re.compile(r"\b(is|are|was|were|be|been|being)\s+\w+ed\b", re.I)
    has_passive = bool(passive_pattern.search(text))
    if has_passive:
        flags.append("Passive voice detected — actor unspecified.")

    attachment_pattern = re.compile(r"\b(with|that|which|who|where)\b.*\b(and|or)\b", re.I)
    has_attachment = bool(attachment_pattern.search(text))
    if has_attachment:
        flags.append("Possible modifier attachment ambiguity.")

    multiple_conjunctions = bool(
        re.search(r"\b(and|or|either|neither)\b.*\b(and|or)\b", sentence)
    )
    if multiple_conjunctions:
        flags.append("Multiple conjunctions may create structural ambiguity.")

    if found_vague:
        primary_class = "Lexical ambiguity"
    elif multiple_conjunctions or has_attachment:
        primary_class = "Syntactic ambiguity"
    elif found_pronouns:
        primary_class = "Semantic ambiguity"
    elif has_passive:
        primary_class = "Syntax ambiguity"
    elif found_modals:
        primary_class = "Pragmatic ambiguity"
    else:
        primary_class = "Clean"

    return primary_class, flags


def compute_metrics(eval_pred):
    """Return macro precision/recall/F1 and weighted F1 for Trainer evaluation."""
    predictions, labels = eval_pred
    if isinstance(predictions, tuple):
        predictions = predictions[0]
    predicted_labels = np.asarray(predictions).argmax(axis=-1)
    labels = np.asarray(labels)

    precision, recall, f1_macro, _ = precision_recall_fscore_support(
        labels,
        predicted_labels,
        average="macro",
        zero_division=0,
    )
    _, _, f1_weighted, _ = precision_recall_fscore_support(
        labels,
        predicted_labels,
        average="weighted",
        zero_division=0,
    )
    return {
        "accuracy": accuracy_score(labels, predicted_labels),
        "precision": precision,
        "recall": recall,
        "f1_macro": f1_macro,
        "f1_weighted": f1_weighted,
    }
