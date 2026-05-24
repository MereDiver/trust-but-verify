"""Local semantic evidence retrieval.

The retriever loads a precomputed NumPy embedding index and searches it with
sentence-transformer embeddings. It intentionally avoids FAISS so the prototype
remains simple to inspect and easy to run locally.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import List

os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("HF_HUB_OFFLINE", os.getenv("HF_HUB_OFFLINE", "1"))

import numpy as np
from sentence_transformers import SentenceTransformer

from src.evidence_store import load_index_npz


@dataclass
class RetrievedEvidence:
    """Evidence document returned by semantic search."""

    id: str
    title: str
    source: str
    url: str
    text: str
    score: float  # cosine similarity


class EvidenceRetriever:
    """Search a local evidence index with cosine similarity."""

    def __init__(
        self,
        index_path: str | Path | None = None,
        model_name: str = "all-MiniLM-L6-v2",
    ) -> None:
        """Load the evidence embeddings, metadata, and embedding model."""
        project_root = Path(__file__).resolve().parents[1]
        data_dir = Path(os.getenv("DATA_DIR", project_root / "data"))
        default_index = Path(os.getenv("EVIDENCE_INDEX", data_dir / "evidence" / "evidence_index.npz"))

        self.index_path = Path(index_path) if index_path else default_index
        self.doc_emb, self.meta = load_index_npz(self.index_path)
        local_only = os.getenv("EMBED_LOCAL_FILES_ONLY", "1") == "1"
        self.model = SentenceTransformer(model_name, local_files_only=local_only)

    def search(self, query: str, top_k: int = 3) -> List[RetrievedEvidence]:
        """Return the top-k local evidence documents for a query claim."""
        if not query.strip():
            return []

        q = self.model.encode(
            [query],
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0].astype(np.float32)

        sims = self.doc_emb @ q
        k = max(1, int(top_k))
        if k >= sims.shape[0]:
            idx = np.argsort(-sims)
        else:
            idx_part = np.argpartition(-sims, kth=k - 1)[:k]
            idx = idx_part[np.argsort(-sims[idx_part])]

        out: List[RetrievedEvidence] = []
        for i in idx:
            m = self.meta[int(i)]
            out.append(
                RetrievedEvidence(
                    id=str(m.get("doc_id", i)),
                    title=str(m.get("title", "")),
                    source=str(m.get("source", "")),
                    url=str(m.get("url", "")),
                    text=str(m.get("text", "")),
                    score=float(sims[int(i)]),
                )
            )
        return out
