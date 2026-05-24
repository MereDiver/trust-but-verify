"""Generate a short evidence-grounded textual summary for inspection."""

from __future__ import annotations

from typing import List, Dict

from src.retrieval import RetrievedEvidence


def generate_grounded_response(
    claims: List[str],
    evidences: List[RetrievedEvidence],
    snippets: List[Dict[str, str]] | None = None,
    max_sources: int = 3,
) -> str:
    """Summarize the main claim and retrieved evidence without adding new facts."""
    if not claims:
        return "No clear claims were detected. Result: indeterminate."
    if not evidences:
        return "No relevant evidence was found. Result: indeterminate."

    top = sorted(evidences, key=lambda e: e.score, reverse=True)[:max_sources]
    top_score = top[0].score if top else 0.0
    if top_score >= 0.45:
        strength = "high"
    elif top_score >= 0.25:
        strength = "moderate"
    else:
        strength = "low"

    sources = "; ".join(f"{e.source} · {e.title}" for e in top)
    quotes = ""
    if snippets:
        quote_parts = []
        for s in snippets[:max_sources]:
            snip = s.get("snippet") or ""
            if snip:
                quote_parts.append(f"\"{snip}\"")
        if quote_parts:
            quotes = " Quotes: " + " ".join(quote_parts)
    claim_text = claims[0]
    return (
        f"Main claim: \"{claim_text}\". "
        f"Retrieved evidence has {strength} relevance. "
        f"Sources: {sources}.{quotes}"
    )
