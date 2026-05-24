"""Build the local semantic evidence index used by retrieval.py."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from dotenv import load_dotenv

from src.evidence_store import load_jsonl, save_index_npz

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.getenv("DATA_DIR", PROJECT_ROOT / "data"))
EVIDENCE_JSONL = Path(os.getenv("EVIDENCE_JSONL", DATA_DIR / "evidence" / "evidence_mock.jsonl"))
EVIDENCE_INDEX = Path(os.getenv("EVIDENCE_INDEX", DATA_DIR / "evidence" / "evidence_index.npz"))
EMBED_MODEL = os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2")


def build_index() -> None:
    """Embed the configured JSONL evidence corpus and save a NumPy index."""
    if not EVIDENCE_JSONL.exists():
        raise FileNotFoundError(f"Evidence corpus does not exist: {EVIDENCE_JSONL}")

    docs = load_jsonl(EVIDENCE_JSONL)
    if not docs:
        raise ValueError("Evidence corpus is empty. Add documents to the configured JSONL file.")

    texts = [d.text for d in docs]

    # Import lazily so normal app startup does not pay the indexing cost.
    from sentence_transformers import SentenceTransformer  # noqa

    model = SentenceTransformer(EMBED_MODEL)

    emb = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=True,
    ).astype(np.float32)

    meta: List[Dict[str, Any]] = []
    for d in docs:
        meta.append(
            {
                "doc_id": d.doc_id,
                "title": d.title,
                "url": d.url,
                "source": d.source,
                "text": d.text,
                "created_at": d.created_at,
                "lang": d.lang,
            }
        )

    save_index_npz(EVIDENCE_INDEX, embeddings=emb, meta=meta)
    print(f"[OK] Index created: {EVIDENCE_INDEX} (+ {EVIDENCE_INDEX.with_suffix('.meta.json')})")
    print(f"[OK] Docs: {len(docs)} | Dim: {emb.shape[1]}")


if __name__ == "__main__":
    build_index()
