"""Loader for the FakeNewsNet PolitiFact/GossipCop CSV files."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import List

from src.ingest.base import IngestItem


def load_fakenewsnet(
    base_dir: Path,
    dataset: str = "politifact",
    split: str = "fake",
    max_items: int = 200,
) -> List[IngestItem]:
    """Load a FakeNewsNet subset and normalize it to IngestItem objects."""
    fname = f"{dataset}_{split}.csv"
    path = base_dir / "fakenewsnet" / fname
    if not path.exists():
        raise FileNotFoundError(f"FakeNewsNet file does not exist: {path}")

    items: List[IngestItem] = []
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            title = (row.get("title") or "").strip()
            url = (row.get("news_url") or "").strip()
            text = title or url
            if not text:
                continue
            items.append(
                IngestItem(
                    uid=str(row.get("id", len(items))),
                    text=text,
                    label=split,
                    source=f"fakenewsnet_{dataset}",
                    url=url or None,
                    created_at=None,
                    lang="en",
                )
            )
            if len(items) >= max_items:
                break
    return items
