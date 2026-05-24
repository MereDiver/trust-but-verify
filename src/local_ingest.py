"""Load ad hoc local files for manual experiments.

The loader accepts JSONL, JSON, CSV, and TSV files and maps common field names
to the small `LocalItem` schema used by the app and experiment runner.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


@dataclass
class LocalItem:
    """Normalized local record consumed by the pipeline wrappers."""

    item_id: str
    text: str
    created_at: Optional[str]
    like_count: int
    retweet_count: int
    source: Optional[str]
    url: Optional[str]


_TEXT_KEYS = ["text", "content", "body", "claim", "statement", "title"]
_ID_KEYS = ["doc_id", "id", "tweet_id", "url"]
_DATE_KEYS = ["created_at", "date", "published", "timestamp"]
_SOURCE_KEYS = ["source", "publisher", "site", "domain"]
_URL_KEYS = ["url", "link"]


def _pick_first(obj: Dict[str, Any], keys: Iterable[str]) -> Optional[str]:
    """Return the first non-empty value among several possible field names."""
    for k in keys:
        val = obj.get(k)
        if val is not None and str(val).strip():
            return str(val)
    return None


def _from_records(records: Iterable[Dict[str, Any]], max_items: int) -> List[LocalItem]:
    """Map raw dictionaries to LocalItem objects with best-effort fields."""
    out: List[LocalItem] = []
    for i, obj in enumerate(records):
        if i >= max_items:
            break
        text = _pick_first(obj, _TEXT_KEYS) or ""
        item_id = _pick_first(obj, _ID_KEYS) or str(i)
        created_at = _pick_first(obj, _DATE_KEYS)
        source = _pick_first(obj, _SOURCE_KEYS)
        url = _pick_first(obj, _URL_KEYS)
        out.append(
            LocalItem(
                item_id=item_id,
                text=text,
                created_at=created_at,
                like_count=0,
                retweet_count=0,
                source=source,
                url=url,
            )
        )
    return out


def _load_jsonl(path: Path, max_items: int) -> List[LocalItem]:
    """Load newline-delimited JSON records."""
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
            if len(records) >= max_items:
                break
    return _from_records(records, max_items=max_items)


def _load_json(path: Path, max_items: int) -> List[LocalItem]:
    """Load either a JSON list of records or a single JSON object."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return _from_records(data, max_items=max_items)
    if isinstance(data, dict):
        return _from_records([data], max_items=1)
    return []


def _load_csv(path: Path, max_items: int) -> List[LocalItem]:
    """Load CSV/TSV-style records using the standard DictReader."""
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            records.append(row)
            if len(records) >= max_items:
                break
    return _from_records(records, max_items=max_items)


def load_local_items(path: Path, max_items: int = 50) -> List[LocalItem]:
    """Load local records by file extension."""
    if not path.exists():
        raise FileNotFoundError(f"File does not exist: {path}")

    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        return _load_jsonl(path, max_items=max_items)
    if suffix == ".json":
        return _load_json(path, max_items=max_items)
    if suffix in {".csv", ".tsv"}:
        return _load_csv(path, max_items=max_items)

    raise ValueError("Unsupported format. Use .jsonl, .json, .csv, or .tsv.")
