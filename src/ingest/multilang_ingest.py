"""Loader for small multilingual test examples."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

from src.ingest.base import IngestItem


def load_multilang(base_dir: Path, split: str = "test", max_items: int = 200) -> List[IngestItem]:
    """Load multilingual JSONL examples into normalized IngestItem objects."""
    path = base_dir / "multilang" / f"{split}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Multilang file does not exist: {path}")

    items: List[IngestItem] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            text = (obj.get("text") or obj.get("claim") or "").strip()
            if not text:
                continue
            items.append(
                IngestItem(
                    uid=str(obj.get("id", len(items))),
                    text=text,
                    label=None,
                    source=str(obj.get("source") or "multilang_test"),
                    url=str(obj.get("url") or "") or None,
                    created_at=str(obj.get("created_at") or "") or None,
                    lang=str(obj.get("lang") or "") or None,
                )
            )
            if len(items) >= max_items:
                break
    return items
