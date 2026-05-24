"""Loader for the LIAR political-claim dataset."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import List

from src.ingest.base import IngestItem


_LIAR_COLUMNS = [
    "id",
    "label",
    "statement",
    "subject",
    "speaker",
    "speaker_job",
    "state",
    "party",
    "barely_true_counts",
    "false_counts",
    "half_true_counts",
    "mostly_true_counts",
    "pants_on_fire_counts",
    "context",
]


def load_liar(base_dir: Path, split: str = "train", max_items: int = 200) -> List[IngestItem]:
    """Load a LIAR TSV split into normalized IngestItem objects."""
    path = base_dir / "liar" / f"{split}.tsv"
    if not path.exists():
        raise FileNotFoundError(f"LIAR file does not exist: {path}")

    items: List[IngestItem] = []
    with path.open("r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        for row in reader:
            if not row:
                continue
            data = dict(zip(_LIAR_COLUMNS, row))
            statement = (data.get("statement") or "").strip()
            if not statement:
                continue
            items.append(
                IngestItem(
                    uid=str(data.get("id", len(items))),
                    text=statement,
                    label=str(data.get("label") or ""),
                    source="liar",
                    url=None,
                    created_at=None,
                    lang="en",
                )
            )
            if len(items) >= max_items:
                break
    return items
