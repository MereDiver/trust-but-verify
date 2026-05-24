"""Optional Ollama-based LLM-as-judge for evidence support.

This module does not ask the model to perform open-ended fact checking. The
prompt explicitly limits the model to judging whether the already retrieved
evidence supports the extracted claims. If Ollama is unavailable or returns
invalid JSON, callers receive `None` and the main pipeline continues.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

import requests

from src.retrieval import RetrievedEvidence


VALID_JUDGE_VERDICTS = {
    "supported",
    "partially_supported",
    "not_supported",
    "insufficient_evidence",
}


def _format_claims(claims: List[str]) -> str:
    """Format extracted claims as a compact bullet list for the judge prompt."""
    if not claims:
        return "- No explicit claims extracted."
    return "\n".join(f"- {claim}" for claim in claims)


def _format_evidence(evidences: List[RetrievedEvidence]) -> str:
    """Format the top evidence snippets while keeping the prompt small."""
    if not evidences:
        return "- No evidence provided."
    lines = []
    for i, e in enumerate(evidences[:5], start=1):
        snippet = (e.text or "").replace("\n", " ").strip()[:700]
        lines.append(f"{i}. Source: {e.source}\nTitle: {e.title}\nSnippet: {snippet}")
    return "\n\n".join(lines)


def build_judge_prompt(text: str, claims: List[str], evidences: List[RetrievedEvidence]) -> str:
    """Build the deterministic, evidence-only judging prompt."""
    return (
        "You are evaluating whether a text is supported by the provided evidence.\n"
        "You must not use external knowledge. Use only the evidence below.\n\n"
        f"Text:\n{text}\n\n"
        f"Claims:\n{_format_claims(claims)}\n\n"
        f"Evidence:\n{_format_evidence(evidences)}\n\n"
        "Return JSON only with:\n"
        "{\n"
        '  "support_score": number from 0 to 100,\n'
        '  "verdict": "supported" | "partially_supported" | "not_supported" | "insufficient_evidence",\n'
        '  "rationale": "short explanation"\n'
        "}\n\n"
        "A score of 100 means fully supported by the evidence.\n"
        "A score of 0 means contradicted or unsupported.\n"
        'Use "insufficient_evidence" when the evidence does not allow a conclusion.'
    )


def _extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    """Parse a JSON object, tolerating models that wrap JSON in extra text."""
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except Exception:
        import re

        m = re.search(r"\{.*\}", text, flags=re.S)
        if not m:
            return None
        try:
            obj = json.loads(m.group(0))
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None


def _parse_judge_json(text: str) -> Optional[Dict[str, Any]]:
    """Validate the judge response schema and score range."""
    obj = _extract_json_object(text)
    if not obj:
        return None
    try:
        support_score = float(obj.get("support_score"))
    except Exception:
        return None
    if support_score < 0 or support_score > 100:
        return None
    verdict = str(obj.get("verdict", "")).strip()
    if verdict not in VALID_JUDGE_VERDICTS:
        return None
    return {
        "support_score": support_score,
        "verdict": verdict,
        "rationale": str(obj.get("rationale", "")).strip(),
    }


def judge_with_ollama(
    text: str,
    claims: List[str],
    evidences: List[RetrievedEvidence],
    model: str = "llama3.1:8b",
) -> Optional[Dict[str, Any]]:
    """Call Ollama and return a validated evidence-support judgment.

    Returns `None` for empty inputs, missing evidence, connection errors, or
    invalid model output. This keeps Ollama optional for local reproducibility.
    """
    if not text or not evidences:
        return None

    url = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
    prompt = build_judge_prompt(text=text, claims=claims, evidences=evidences)
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0},
    }

    try:
        r = requests.post(url, json=payload, timeout=60)
        r.raise_for_status()
        data = r.json()
        return _parse_judge_json((data.get("response") or "").strip())
    except Exception:
        return None
