from pathlib import Path

import pandas as pd


ORIGINAL_LABEL_MAP = {
    1: "Lexical ambiguity",
    2: "Syntactic ambiguity",
    3: "Semantic ambiguity",
    4: "Syntax ambiguity",
    5: "Pragmatic ambiguity",
    6: "Clean",
}


def load_data(file_path: str | Path) -> pd.DataFrame:
    """Load the headerless Latin-1 CSV and keep the first row for each sentence."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    df = pd.read_csv(
        path,
        header=None,
        names=["text", "label"],
        encoding="latin-1",
        dtype="string",
        keep_default_na=False,
    )
    df["text"] = df["text"].str.strip()
    df["label"] = df["label"].str.strip()

    missing_text = df["text"].eq("")
    missing_label = df["label"].eq("")
    if missing_text.any() or missing_label.any():
        raise ValueError(
            "Dataset contains missing values: "
            f"{int(missing_text.sum())} empty texts and "
            f"{int(missing_label.sum())} empty labels."
        )

    valid_labels = {str(label) for label in ORIGINAL_LABEL_MAP}
    invalid_labels = sorted(set(df["label"]) - valid_labels)
    if invalid_labels:
        raise ValueError(f"Dataset contains invalid numeric labels: {invalid_labels}")

    exact_duplicate_rows = int(df.duplicated(subset=["text", "label"]).sum())
    conflicting_texts = int(
        (df.groupby("text", sort=False)["label"].nunique() > 1).sum()
    )
    duplicate_text_rows = int(df["text"].duplicated(keep="first").sum())

    # Keep the first source occurrence when identical sentences have conflicting labels.
    df = df.drop_duplicates(subset=["text"], keep="first").reset_index(drop=True)
    df["label"] = df["label"].astype("int64")

    print(
        f"Loaded {len(df):,} unique sentences from {path} "
        f"({exact_duplicate_rows:,} exact duplicate rows removed; "
        f"{conflicting_texts:,} conflicting-label sentences reported; "
        f"{duplicate_text_rows:,} repeated sentence rows removed, keeping the first)."
    )
    return df
