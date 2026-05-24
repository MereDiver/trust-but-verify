"""Lightweight claim extraction for short texts.

The prototype approximates claims with sentence-level heuristics rather than an
external model. This keeps the reproducible path local and makes the extraction
step easy to explain in the thesis methodology.
"""

from __future__ import annotations

import re
from typing import List

SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def extract_claims(pivot_en: str, max_claims: int = 2) -> List[str]:
    """Select the most assertion-like sentences from the English pivot text."""
    text = (pivot_en or "").strip()
    if not text:
        return []

    sents = [s.strip() for s in SENT_SPLIT.split(text) if s.strip()]
    # Prefer longer declarative/assertive sentences because they tend to be
    # better retrieval queries than fragments or reactions.
    scored = []
    for s in sents:
        score = 0
        low = s.lower()
        if any(k in low for k in [" is ", " are ", " was ", " were ", " claims ", " says ", " proves ", " evidence "]):
            score += 2
        if len(s) >= 30:
            score += 1
        scored.append((score, s))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [s for _, s in scored[:max_claims]]
