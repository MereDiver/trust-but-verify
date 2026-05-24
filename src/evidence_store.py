"""Storage helpers for the local evidence corpus and embedding index."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np


@dataclass(frozen=True)
class EvidenceDoc:
    """One evidence document before embedding/indexing."""

    doc_id: str
    title: str
    url: str
    source: str
    text: str
    created_at: Optional[str] = None
    lang: Optional[str] = None


def load_jsonl(path: Path) -> List[EvidenceDoc]:
    """Load evidence documents from a JSONL corpus file."""
    docs: List[EvidenceDoc] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            docs.append(
                EvidenceDoc(
                    doc_id=str(obj.get("doc_id") or obj.get("id") or obj.get("url") or len(docs)),
                    title=str(obj.get("title") or ""),
                    url=str(obj.get("url") or ""),
                    source=str(obj.get("source") or obj.get("publisher") or "unknown"),
                    text=str(obj.get("text") or obj.get("content") or ""),
                    created_at=obj.get("created_at"),
                    lang=obj.get("lang"),
                )
            )
    return docs


def save_index_npz(index_path: Path, embeddings: np.ndarray, meta: List[Dict[str, Any]]) -> None:
    """Save embeddings and sidecar metadata for local semantic retrieval."""
    index_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(index_path, embeddings=embeddings.astype(np.float32))
    meta_path = index_path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def load_index_npz(index_path: Path) -> tuple[np.ndarray, List[Dict[str, Any]]]:
    """Load local evidence embeddings and metadata from disk."""
    data = np.load(index_path)
    embeddings = data["embeddings"].astype(np.float32)
    meta_path = index_path.with_suffix(".meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return embeddings, meta
