"""Context/evidence relevance scoring.

This module scores whether the retrieved evidence appears semantically relevant
to the extracted claims. It does not decide truth by itself; contradiction and
support are handled more explicitly by the optional LLM-as-judge.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Dict

from src.retrieval import RetrievedEvidence


@dataclass
class ContextScore:
    """Evidence relevance signal in [-1, +1] plus explanatory diagnostics."""

    context_score: float
    signals: Dict[str, float]
    rationale: List[str]


def score_context(claims: List[str], evidences: List[RetrievedEvidence]) -> ContextScore:
    """Estimate context strength from retrieved-evidence similarity.

    This is a retrieval-quality baseline: high similarity means the system found
    potentially relevant material, not that the claim is proven true.
    """
    signals: Dict[str, float] = {}
    rationale: List[str] = []

    if not claims:
        return ContextScore(0.0, {"no_claims": 1.0}, ["No clear claims were extracted (context baseline)."])

    if not evidences:
        return ContextScore(-0.4, {"no_evidence": 1.0}, ["Penalty: no relevant evidence was retrieved."])

    top_sim = max(e.score for e in evidences) if evidences else 0.0
    avg_sim = sum(e.score for e in evidences) / max(1, len(evidences))

    signals["top_similarity"] = float(top_sim)
    signals["avg_similarity"] = float(avg_sim)

    # MiniLM cosine similarities often fall in roughly 0.2-0.6 for this kind of
    # short-text retrieval, so these thresholds are intentionally coarse.
    if top_sim < 0.25:
        context = -0.3
        rationale.append("Penalty: retrieved evidence has low similarity (weak context).")
    elif top_sim < 0.45:
        context = 0.1
        rationale.append("Small bonus: moderately relevant evidence was retrieved.")
    else:
        context = 0.35
        rationale.append("Bonus: highly relevant evidence was retrieved (baseline).")

    rationale.append(f"Claims: {len(claims)} | Evidences: {len(evidences)} | top_sim={top_sim:.3f}")
    return ContextScore(context, signals, rationale)
