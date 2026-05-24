"""Optional supervised baseline: TF-IDF features plus Logistic Regression.

This module is kept as an optional comparison baseline. The main thesis pipeline
does not require it, and the final score includes it only when explicitly
configured. That separation makes it clear which results come from transparent
heuristics/evidence retrieval and which come from a trained classifier.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import List, Optional

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.ingest import load_dataset_items
from src.preprocess import preprocess


def label_to_binary(label: Optional[str]) -> Optional[int]:
    """Map supported dataset labels to binary reliability targets."""
    if label is None:
        return None
    low = str(label).strip().lower()
    if not low:
        return None
    liar_true = {"true", "mostly-true", "half-true"}
    liar_false = {"false", "pants-fire", "barely-true"}
    if low in liar_true:
        return 1
    if low in liar_false:
        return 0
    if low in {"supports", "supported"}:
        return 1
    if low in {"refutes", "refuted"}:
        return 0
    if low in {"not enough info", "nei"}:
        return None
    if low in {"real", "true"}:
        return 1
    if low in {"fake", "false"}:
        return 0
    return None


def train_supervised(
    dataset_key: str,
    split: str,
    model_path: Path,
    max_items: int = 2000,
) -> Path:
    """Train and save a lightweight text classifier on a selected dataset split."""
    data_dir = Path(os.getenv("DATASETS_DIR", Path(__file__).resolve().parents[1] / "data" / "datasets"))
    items = load_dataset_items(data_dir, dataset_key, split, max_items=max_items)
    texts: List[str] = []
    labels: List[int] = []

    for it in items:
        y = label_to_binary(it.label)
        if y is None:
            continue
        pre = preprocess(it.text)
        texts.append(pre.pivot_en or it.text)
        labels.append(y)

    if not texts:
        raise ValueError("No binary-labeled examples were available for training.")

    model = Pipeline(
        steps=[
            ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
            ("clf", LogisticRegression(max_iter=1000)),
        ]
    )
    model.fit(texts, labels)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    return model_path


def load_model(model_path: Path):
    """Load a previously trained supervised baseline model."""
    return joblib.load(model_path)


def predict_proba(model, texts: List[str]) -> List[float]:
    """Return P(reliable/supports) for each input text."""
    if not texts:
        return []
    probs = model.predict_proba(texts)
    return [float(p[1]) for p in probs]


def main() -> None:
    """CLI entry point for training the optional supervised baseline."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="liar")
    parser.add_argument("--split", default="train")
    parser.add_argument("--model-path", default="data/models/verifier.joblib")
    parser.add_argument("--max-items", type=int, default=2000)
    args = parser.parse_args()

    model_path = Path(args.model_path)
    out = train_supervised(args.dataset, args.split, model_path, max_items=int(args.max_items))
    print(f"[OK] Model saved to: {out}")


if __name__ == "__main__":
    main()
