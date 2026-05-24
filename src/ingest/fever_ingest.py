"""Loader for FEVER claim-verification data."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

from src.ingest.base import IngestItem


_SPLIT_MAP = {
    "train": "train.jsonl",
    "dev": "shared_task_dev.jsonl",
}


def load_fever(base_dir: Path, split: str = "train", max_items: int = 200) -> List[IngestItem]:
    """Load a FEVER JSONL split into normalized IngestItem objects."""
    filename = _SPLIT_MAP.get(split, f"{split}.jsonl")
    path = base_dir / "fever" / filename
    if not path.exists():
        raise FileNotFoundError(f"FEVER file does not exist: {path}")

    items: List[IngestItem] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            claim = (obj.get("claim") or "").strip()
            if not claim:
                continue
            items.append(
                IngestItem(
                    uid=str(obj.get("id", len(items))),
                    text=claim,
                    label=str(obj.get("label") or ""),
                    source="fever",
                    url=None,
                    created_at=None,
                    lang="en",
                )
            )
            if len(items) >= max_items:
                break
    return items
