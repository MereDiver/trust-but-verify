"""Transparent heuristic baseline for reliability scoring.

The baseline is intentionally simple and explainable. It combines linguistic
signals, social-media artifacts, URL categories, engagement, and evidence
similarity into a probability-like reliability estimate using fixed weights.
It is not presented as a trained fact-checking model.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Dict, List, Optional

EMOTIVE = re.compile(r"\b(shocking|outrage|disgusting|traitor|scandal|corrupt|fraud|lies)\b", re.I)
ABSOLUTES = re.compile(r"\b(always|never|everyone|no one|proof|guaranteed)\b", re.I)
EXCLAMS = re.compile(r"!{2,}")
ALLCAPS = re.compile(r"\b[A-Z]{5,}\b")


@dataclass
class ScoreResult:
    """Baseline reliability probability plus feature values and rationale."""

    p_reliability: float
    features: Dict[str, float]
    rationale: List[str]


def sigmoid(x: float) -> float:
    """Map a linear score to the [0, 1] probability range."""
    return 1.0 / (1.0 + math.exp(-x))


def score_text(
    pivot_en: str,
    has_url: bool,
    like_count: int,
    retweet_count: int,
    evidence_sim_max: Optional[float] = None,
    hashtag_count: int = 0,
    mention_count: int = 0,
    emoji_count: int = 0,
    url_categories: Optional[List[str]] = None,
) -> ScoreResult:
    """Score one text with fixed, inspectable heuristic features.

    `evidence_sim_max` is the maximum cosine similarity of retrieved evidence.
    It is discretized before scoring to avoid giving excessive precision to a
    noisy retrieval proxy.
    """
    text = pivot_en or ""
    f: Dict[str, float] = {}

    f["emotive_terms"] = 1.0 if EMOTIVE.search(text) else 0.0
    f["absolutes"] = 1.0 if ABSOLUTES.search(text) else 0.0
    f["many_exclamations"] = 1.0 if EXCLAMS.search(text) else 0.0
    f["allcaps"] = 1.0 if ALLCAPS.search(text) else 0.0
    f["has_url"] = 1.0 if has_url else 0.0
    f["hashtag_norm"] = min(max(0, hashtag_count) / 5.0, 1.0)
    f["mention_norm"] = min(max(0, mention_count) / 3.0, 1.0)
    f["emoji_norm"] = min(max(0, emoji_count) / 5.0, 1.0)
    f["url_news"] = 1.0 if url_categories and "news" in url_categories else 0.0
    f["url_social"] = 1.0 if url_categories and "social" in url_categories else 0.0

    eng = math.log1p(max(0, like_count) + max(0, retweet_count))
    f["engagement_log"] = min(eng / 6.0, 1.0)

    # Discretize evidence similarity: this is an explainable support signal,
    # not a calibrated entailment model.
    sim = float(evidence_sim_max) if evidence_sim_max is not None else None
    if sim is None:
        f["evidence_support"] = 0.0
    elif sim >= 0.45:
        f["evidence_support"] = 1.0
    else:
        f["evidence_support"] = 0.0

    z = 0.0
    z += -0.9 * f["emotive_terms"]
    z += -0.7 * f["absolutes"]
    z += -0.6 * f["many_exclamations"]
    z += -0.5 * f["allcaps"]
    z += +0.4 * f["has_url"]
    z += -0.2 * f["hashtag_norm"]
    z += -0.1 * f["mention_norm"]
    z += -0.2 * f["emoji_norm"]
    z += +0.2 * f["url_news"]
    z += -0.1 * f["url_social"]
    z += +0.2 * f["engagement_log"]
    z += +0.6 * f["evidence_support"]

    p = sigmoid(z)

    rationale: List[str] = []
    if f["emotive_terms"]:
        rationale.append("Penalty: emotional or sensationalist terms detected (baseline).")
    if f["absolutes"]:
        rationale.append("Penalty: absolutist language detected (baseline).")
    if f["many_exclamations"]:
        rationale.append("Penalty: repeated exclamation marks detected (baseline).")
    if f["allcaps"]:
        rationale.append("Penalty: all-caps words detected (baseline).")
    if f["has_url"]:
        rationale.append("Bonus: contains a URL, which may support verification (baseline).")
    if f["engagement_log"] > 0.6:
        rationale.append("Small bonus: moderate engagement, which is not evidence of truth (baseline).")
    if f["hashtag_norm"] > 0.6:
        rationale.append("Small penalty: many hashtags detected.")
    if f["mention_norm"] > 0.6:
        rationale.append("Small penalty: many mentions detected.")
    if f["emoji_norm"] > 0.6:
        rationale.append("Small penalty: many emojis detected.")
    if f["url_news"]:
        rationale.append("Small bonus: recognized news domain detected.")
    if f["url_social"]:
        rationale.append("Small penalty: social-media domain detected.")
    if sim is None:
        rationale.append("Evidence: no evidence similarity was available.")
    elif f["evidence_support"] == 1.0:
        rationale.append(f"Evidence: semantic support found (sim≈{sim:.2f}).")
    else:
        rationale.append(f"Evidence: weak semantic support (sim≈{sim:.2f}).")

    return ScoreResult(p_reliability=float(p), features=f, rationale=rationale)
