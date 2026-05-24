"""Shared ingestion data structure for supported datasets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class IngestItem:
    """Dataset-normalized item passed to the experiment/app wrappers."""

    uid: str
    text: str
    label: Optional[str]
    source: str
    url: Optional[str]
    created_at: Optional[str]
    lang: Optional[str]
