"""Central orchestration for the local disinformation-analysis prototype.

The pipeline deliberately keeps each step independent and failure-tolerant:
preprocessing, claim extraction, retrieval, scoring, and optional LLM judging can
fail or be disabled without crashing the whole analysis. This is important for
the thesis setting because reproducible case logs are more useful than hard
failures when optional services such as Ollama or external OSINT APIs are absent.
"""

from __future__ import annotations

import math
import os
import socket
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("HF_HUB_OFFLINE", os.getenv("HF_HUB_OFFLINE", "1"))

import numpy as np
from sentence_transformers import SentenceTransformer

from src.claim_extraction import extract_claims
from src.context_scoring import score_context
from src.external_sources import fetch_factcheck, fetch_newsapi, fetch_wikidata, fetch_wikipedia
from src.grounded_response import generate_grounded_response
from src.linguistic import analyze_texts
from src.llm_verifier import judge_with_ollama
from src.preprocess import preprocess
from src.retrieval import EvidenceRetriever, RetrievedEvidence
from src.scoring import score_text
from src.supervised_verifier import load_model as load_supervised_model
from src.supervised_verifier import predict_proba as supervised_predict


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.getenv("DATA_DIR", PROJECT_ROOT / "data"))
DEFAULT_EVIDENCE_INDEX = Path(os.getenv("EVIDENCE_INDEX", DATA_DIR / "evidence" / "evidence_index.npz"))
DEFAULT_EMBED_MODEL = os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2")


@lru_cache(maxsize=2)
def _get_embedder(model_name: str) -> SentenceTransformer:
    """Load and cache the sentence-transformer used for semantic similarity."""
    local_only = os.getenv("EMBED_LOCAL_FILES_ONLY", "1") == "1"
    return SentenceTransformer(model_name, local_files_only=local_only)


@lru_cache(maxsize=2)
def _get_retriever(index_path: str, model_name: str) -> EvidenceRetriever:
    return EvidenceRetriever(index_path=Path(index_path), model_name=model_name)


@lru_cache(maxsize=2)
def _get_supervised_model(model_path: str):
    return load_supervised_model(Path(model_path))


def _safe_float(value: Any) -> Optional[float]:
    """Convert numeric outputs to float while filtering missing/invalid values."""
    try:
        if value is None:
            return None
        out = float(value)
        if math.isnan(out) or math.isinf(out):
            return None
        return out
    except Exception:
        return None


def _weighted_final(
    baseline_score: Optional[float],
    context_score: Optional[float],
    supervised_score: Optional[float],
    llm_score: Optional[float],
    config: Dict[str, Any],
) -> Optional[float]:
    """Combine available probability-like components using configurable weights.

    Baseline, supervised, and LLM scores are already probabilities in [0, 1].
    The context score is a relevance signal in [-1, 1], so it is mapped to
    [0, 1] before weighting. Missing components are ignored and the remaining
    positive weights are renormalized.
    """
    components: List[tuple[float, float]] = []
    if baseline_score is not None:
        components.append((baseline_score, float(config.get("baseline_weight", 0.5))))
    if context_score is not None:
        context_as_probability = max(0.0, min(1.0, (context_score + 1.0) / 2.0))
        components.append((context_as_probability, float(config.get("context_weight", 0.3))))
    if config.get("include_supervised_in_final", False) and supervised_score is not None:
        components.append((supervised_score, float(config.get("supervised_weight", 0.2))))
    if config.get("include_llm_in_final", True) and llm_score is not None:
        components.append((llm_score, float(config.get("llm_weight", 0.2))))

    total = sum(weight for _, weight in components if weight > 0)
    if not components or total <= 0:
        return None
    return sum(score * weight for score, weight in components if weight > 0) / total


def _verdict_from_score(score: Optional[float], low_threshold: float = 0.45, high_threshold: float = 0.60) -> str:
    """Map the final reliability probability to a readable score verdict."""
    if score is None:
        return "score_not_available"
    if score >= high_threshold:
        return "score_indicates_likely_reliable"
    if score <= low_threshold:
        return "score_indicates_likely_unreliable"
    return "score_indicates_uncertain"


def _evidence_judge_label(llm_judge_verdict: Optional[str]) -> Optional[str]:
    """Translate raw LLM judge labels into explicit evidence-support labels."""
    mapping = {
        "supported": "retrieved_evidence_supports_claim",
        "partially_supported": "retrieved_evidence_partially_supports_claim",
        "not_supported": "retrieved_evidence_does_not_support_claim",
        "insufficient_evidence": "retrieved_evidence_is_insufficient",
    }
    if llm_judge_verdict is None:
        return None
    return mapping.get(llm_judge_verdict, "retrieved_evidence_judge_unknown")


def _primary_verdict(score_verdict: str, evidence_judge_verdict: Optional[str]) -> str:
    """Prefer direct evidence-judge verdicts over generic score verdicts."""
    return evidence_judge_verdict or score_verdict


def _relevance_label(context_score: Optional[float]) -> str:
    """Convert the context relevance score to a compact diagnostic label."""
    if context_score is None:
        return "not_calculated"
    if context_score >= 0.25:
        return "strong_retrieved_context"
    if context_score <= -0.25:
        return "weak_or_missing_retrieved_context"
    return "moderate_retrieved_context"


def _label_to_binary(label: str | None) -> int | None:
    """Normalize common dataset labels to 1=reliable/supports and 0=unreliable/refutes."""
    if label is None:
        return None
    low = str(label).strip().lower()
    if not low:
        return None
    if low in {"true", "mostly-true", "half-true", "supports", "supported", "real"}:
        return 1
    if low in {"false", "pants-fire", "barely-true", "refutes", "refuted", "fake"}:
        return 0
    return None


def _is_online(timeout: float = 1.5) -> bool:
    """Best-effort connectivity check used before optional external OSINT calls."""
    try:
        socket.create_connection(("1.1.1.1", 53), timeout=timeout)
        return True
    except OSError:
        return False


def _score_external_evidence(query_text: str, items: list[dict], model_name: str) -> list[RetrievedEvidence]:
    """Assign cosine-similarity scores to external OSINT results.

    External APIs return heterogeneous dictionaries. This helper converts them
    into the same `RetrievedEvidence` shape used by the local index, allowing a
    single reranking and display path.
    """
    if not items or not query_text.strip():
        return []
    model = _get_embedder(model_name)
    q = model.encode([query_text], normalize_embeddings=True, show_progress_bar=False)[0]
    texts = []
    for it in items:
        body = it.get("text") or ""
        title = it.get("title") or ""
        texts.append(f"{title} {body}".strip())
    emb = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    sims = emb @ q

    out: list[RetrievedEvidence] = []
    for it, sim in zip(items, sims):
        out.append(
            RetrievedEvidence(
                id=str(it.get("id", "")),
                title=str(it.get("title", "")),
                source=str(it.get("source", "")),
                url=str(it.get("url", "")),
                text=str(it.get("text", "")),
                score=float(sim),
            )
        )
    return out


def _dedupe_evidence(evidences: list[RetrievedEvidence]) -> list[RetrievedEvidence]:
    """Remove near-duplicate evidence items by URL, title, and leading text."""
    seen: set[tuple[str, str, str]] = set()
    out: list[RetrievedEvidence] = []
    for ev in evidences:
        key = ((ev.url or "").strip(), (ev.title or "").strip().lower(), (ev.text or "")[:160].strip().lower())
        if key in seen:
            continue
        seen.add(key)
        out.append(ev)
    return out


def _rerank_evidence(query_text: str, evidences: list[RetrievedEvidence], model_name: str, top_k: int = 5) -> list[RetrievedEvidence]:
    """Rerank combined local/external evidence against the query claim."""
    evidences = _dedupe_evidence(evidences)
    if not evidences or not query_text.strip():
        return []
    model = _get_embedder(model_name)
    q = model.encode([query_text], normalize_embeddings=True, show_progress_bar=False)[0]
    texts = []
    for e in evidences:
        body = e.text or ""
        texts.append(f"{e.title} {body}".strip())
    emb = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    sims = emb @ q
    scored: list[RetrievedEvidence] = []
    for e, score in zip(evidences, sims):
        scored.append(
            RetrievedEvidence(
                id=e.id,
                title=e.title,
                source=e.source,
                url=e.url,
                text=e.text,
                score=float(score),
            )
        )
    scored.sort(key=lambda x: x.score, reverse=True)
    return scored[: max(1, int(top_k))]


def _best_snippet(claim: str, text: str, model_name: str) -> str:
    """Select the sentence most semantically similar to the claim for display."""
    if not claim or not text:
        return ""
    parts = [p.strip() for p in text.replace("!", ".").replace("?", ".").split(".") if p.strip()]
    if not parts:
        return text[:240]
    model = _get_embedder(model_name)
    claim_vec = model.encode([claim], normalize_embeddings=True, show_progress_bar=False)[0]
    sent_vecs = model.encode(parts, normalize_embeddings=True, show_progress_bar=False)
    sims = sent_vecs @ claim_vec
    best_idx = int(np.argmax(sims))
    snippet = parts[best_idx]
    return snippet if len(snippet) <= 240 else snippet[:240] + "..."


def _align_claims_evidence(claims: list[str], evidences: list[RetrievedEvidence], model_name: str) -> list[dict]:
    """Return the single best evidence item for each extracted claim."""
    if not claims or not evidences:
        return []
    model = _get_embedder(model_name)
    claim_emb = model.encode(claims, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    ev_texts = []
    for ev in evidences:
        text = ev.text or ""
        ev_texts.append(f"{ev.title} {text[:600]}".strip())
    ev_emb = model.encode(ev_texts, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    sims = claim_emb @ ev_emb.T

    out: list[dict] = []
    for i, claim in enumerate(claims):
        j = int(np.argmax(sims[i]))
        ev = evidences[j]
        out.append(
            {
                "claim": claim,
                "evidence_title": ev.title,
                "evidence_source": ev.source,
                "evidence_url": ev.url,
                "score": round(float(sims[i][j]), 4),
            }
        )
    return out


def _align_top_k(claims: list[str], evidences: list[RetrievedEvidence], model_name: str, k: int = 2) -> list[dict]:
    """Return the top-k evidence candidates for each extracted claim."""
    if not claims or not evidences:
        return []
    model = _get_embedder(model_name)
    claim_emb = model.encode(claims, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    ev_texts = []
    for ev in evidences:
        text = ev.text or ""
        ev_texts.append(f"{ev.title} {text[:600]}".strip())
    ev_emb = model.encode(ev_texts, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    sims = claim_emb @ ev_emb.T

    out: list[dict] = []
    for i, claim in enumerate(claims):
        idx = np.argsort(-sims[i])[: max(1, int(k))]
        claim_evidences = []
        for j in idx:
            ev = evidences[int(j)]
            claim_evidences.append(
                {
                    "title": ev.title,
                    "source": ev.source,
                    "url": ev.url,
                    "score": round(float(sims[i][j]), 4),
                }
            )
        out.append({"claim": claim, "evidences": claim_evidences})
    return out


def _evidence_dict(ev: RetrievedEvidence, claim: str, model_name: str, best_snippet: bool = True) -> dict:
    """Serialize a retrieved evidence object for Streamlit and JSON output."""
    if best_snippet:
        snippet = _best_snippet(claim, ev.text, model_name)
    else:
        snippet = (ev.text[:240] + "...") if len(ev.text) > 240 else ev.text
    return {
        "doc_id": ev.id,
        "title": ev.title,
        "url": ev.url,
        "source": ev.source,
        "score": round(ev.score, 4),
        "snippet": snippet,
    }


def _build_rationale(
    baseline_rationale: list[str],
    context_rationale: list[str],
    llm_rationale: Optional[str],
    final_score: Optional[float],
    scores: dict,
) -> str:
    """Build the human-readable explanation shown in the UI and exports."""
    parts = [
        "The score is an explainable estimate, not a definitive fact-check.",
        "Available components were combined only when enabled and successfully computed.",
        "Scores: "
        + ", ".join(f"{k}={round(v, 4) if isinstance(v, float) else v}" for k, v in scores.items())
        + ".",
    ]
    if final_score is not None:
        parts.append(f"Final score={final_score:.4f}.")
    if baseline_rationale:
        parts.append("Baseline: " + " ".join(baseline_rationale))
    if context_rationale:
        parts.append("Evidence relevance: " + " ".join(context_rationale))
    if llm_rationale:
        parts.append("LLM-as-judge: " + llm_rationale)
    return " ".join(parts)


def run_pipeline(
    input_text: str,
    source: str = "manual",
    metadata: dict | None = None,
    config: dict | None = None,
) -> dict:
    """Run the full local analysis pipeline for one text.

    Parameters
    ----------
    input_text:
        Text to analyze. It can come from manual input, a dataset item, a local
        file, or an optional X/Twitter fetch.
    source:
        Short provenance label stored in the output metadata.
    metadata:
        Optional fields such as labels, IDs, URLs, timestamps, or engagement
        counts. These are used for reproducible exports and some baseline
        features.
    config:
        Runtime switches and weights. Missing options fall back to conservative
        local defaults.

    Returns
    -------
    dict
        A structured result containing cleaned/pivot text, claims, evidence,
        component scores, final score, verdict labels, rationale, limitations,
        and metadata. Optional failures are captured in `limitations`.
    """
    cfg = config or {}
    meta = metadata.copy() if metadata else {}
    limitations: list[str] = []

    result: dict[str, Any] = {
        "original_text": input_text,
        "cleaned_text": "",
        "detected_language": None,
        "pivot_text": "",
        "extracted_claims": [],
        "retrieved_evidences": [],
        "baseline_score": None,
        "context_score": None,
        "llm_judge_score": None,
        "llm_judge_status": "llm_judge_not_enabled",
        "evidence_judge_verdict": None,
        "final_score": None,
        "primary_verdict": "score_not_available",
        "verdict": "score_not_available",
        "rationale": "",
        "limitations": limitations,
        "metadata": {"source": source, **meta},
    }

    if not (input_text or "").strip():
        limitations.append("Input text is empty.")
        result["rationale"] = "No analysis was possible because the input text is empty."
        return result

    # These defaults keep the experiment local-first and reproducible.
    embed_model = str(cfg.get("embed_model", DEFAULT_EMBED_MODEL))
    evidence_top_k = int(cfg.get("evidence_top_k", 3))
    external_top_k = int(cfg.get("external_top_k", 2))
    external_cache = bool(cfg.get("external_cache", True))

    try:
        pre = preprocess(input_text)
        result["cleaned_text"] = pre.cleaned
        result["detected_language"] = pre.detected_lang
        result["pivot_text"] = pre.pivot_en
        result["metadata"].update(
            {
                "translation_used": pre.translation_used,
                "translation_mode": os.getenv("TRANSLATION_MODE", "off"),
                "hashtags": pre.hashtags,
                "mentions": pre.mentions,
                "url_domains": pre.url_domains,
                "url_categories": pre.url_categories,
                "url_count": pre.url_count,
                "emoji_count": pre.emoji_count,
            }
        )
    except Exception as exc:
        limitations.append(f"Preprocessing failed: {exc}")
        result["cleaned_text"] = input_text.strip()
        result["pivot_text"] = input_text.strip()

    pivot = result["pivot_text"] or result["cleaned_text"] or input_text

    try:
        # Claim extraction is intentionally lightweight: it approximates the
        # main checkable statements without depending on an external LLM.
        result["extracted_claims"] = extract_claims(pivot, max_claims=int(cfg.get("max_claims", 2)))
    except Exception as exc:
        limitations.append(f"Claim extraction failed: {exc}")

    claims = result["extracted_claims"]
    query_text = claims[0] if claims else pivot

    linguistic = None
    if cfg.get("use_linguistic", False):
        try:
            linguistic = analyze_texts([pivot], n_topics=int(cfg.get("topic_k", 3)))
            sentiment = linguistic["sentiments"][0]
            result["metadata"].update(
                {
                    "sentiment_label": sentiment.label,
                    "sentiment_score": sentiment.score,
                    "entities": linguistic["entities"][0],
                    "topic_label": linguistic["topic_labels"][0] if linguistic["topic_labels"] else None,
                    "emotion_top": linguistic["top_emotions"][0],
                    "emotion_counts": linguistic["emotions"][0],
                }
            )
        except Exception as exc:
            limitations.append(f"Linguistic analysis failed: {exc}")

    local_evidences: list[RetrievedEvidence] = []
    external_evidences: list[RetrievedEvidence] = []

    if cfg.get("use_local_evidence", True):
        try:
            index_path = Path(cfg.get("evidence_index", DEFAULT_EVIDENCE_INDEX))
            if not index_path.exists():
                limitations.append(f"Local evidence index not found: {index_path}")
            else:
                retriever = _get_retriever(str(index_path), embed_model)
                local_evidences = retriever.search(query_text, top_k=evidence_top_k)
        except Exception as exc:
            limitations.append(f"Local evidence retrieval failed: {exc}")
    else:
        limitations.append("Local evidence retrieval disabled.")

    if cfg.get("use_external", False):
        # External sources are optional OSINT demonstrations. They are cached
        # and disabled by default so the main experiment can run offline.
        if cfg.get("auto_offline", True) and not _is_online():
            limitations.append("External OSINT disabled because the network appears offline.")
        else:
            ext_items: list[dict] = []
            if cfg.get("use_wikipedia", True):
                try:
                    ext_items += fetch_wikipedia(query_text, max_results=external_top_k, use_cache=external_cache)
                except Exception as exc:
                    limitations.append(f"Wikipedia retrieval failed: {exc}")
            if cfg.get("use_wikidata", False):
                try:
                    ext_items += fetch_wikidata(query_text, max_results=external_top_k, use_cache=external_cache)
                except Exception as exc:
                    limitations.append(f"Wikidata retrieval failed: {exc}")
            if cfg.get("use_newsapi", False):
                if not os.getenv("NEWS_API_KEY", "").strip():
                    limitations.append("NewsAPI enabled but NEWS_API_KEY is missing.")
                else:
                    try:
                        ext_items += fetch_newsapi(query_text, max_results=external_top_k, use_cache=external_cache)
                    except Exception as exc:
                        limitations.append(f"NewsAPI retrieval failed: {exc}")
            if cfg.get("use_factcheck", False):
                if not os.getenv("FACTCHECK_API_KEY", "").strip():
                    limitations.append("FactCheck enabled but FACTCHECK_API_KEY is missing.")
                else:
                    try:
                        ext_items += fetch_factcheck(query_text, max_results=external_top_k, use_cache=external_cache)
                    except Exception as exc:
                        limitations.append(f"FactCheck retrieval failed: {exc}")
            try:
                external_evidences = _score_external_evidence(query_text, ext_items, embed_model)
            except Exception as exc:
                limitations.append(f"External evidence scoring failed: {exc}")
    else:
        limitations.append("External OSINT disabled.")

    all_evidences = local_evidences + external_evidences
    reranked: list[RetrievedEvidence] = []
    try:
        # Local and external evidence share the same semantic reranking step.
        reranked = _rerank_evidence(query_text, all_evidences, embed_model, top_k=evidence_top_k)
    except Exception as exc:
        limitations.append(f"Evidence reranking failed: {exc}")

    result["retrieved_evidences"] = [_evidence_dict(ev, query_text, embed_model) for ev in reranked]
    result["local_evidence"] = [_evidence_dict(ev, query_text, embed_model, best_snippet=False) for ev in local_evidences]
    result["external_evidence"] = [_evidence_dict(ev, query_text, embed_model, best_snippet=False) for ev in external_evidences]
    result["evidence_source_type"] = (
        "local+external"
        if local_evidences and external_evidences
        else "local"
        if local_evidences
        else "external"
        if external_evidences
        else "none"
    )

    context_rationale: list[str] = []
    if reranked:
        try:
            context = score_context(claims, reranked)
            result["context_score"] = _safe_float(context.context_score)
            context_rationale = context.rationale
        except Exception as exc:
            limitations.append(f"Context scoring failed: {exc}")

    ev_max = max((ev.score for ev in reranked), default=None)
    baseline_rationale: list[str] = []
    try:
        # The baseline is a transparent heuristic probability, not a classifier
        # trained on the evaluation cases.
        score = score_text(
            pivot_en=pivot,
            has_url=bool(result["metadata"].get("url_count")),
            like_count=int(meta.get("like_count", 0) or 0),
            retweet_count=int(meta.get("retweet_count", 0) or 0),
            evidence_sim_max=ev_max,
            hashtag_count=len(result["metadata"].get("hashtags") or []),
            mention_count=len(result["metadata"].get("mentions") or []),
            emoji_count=int(result["metadata"].get("emoji_count") or 0),
            url_categories=result["metadata"].get("url_categories") or [],
        )
        result["baseline_score"] = _safe_float(score.p_reliability)
        result["baseline_features"] = score.features
        baseline_rationale = score.rationale
    except Exception as exc:
        limitations.append(f"Baseline scoring failed: {exc}")

    supervised_score = None
    if cfg.get("use_supervised", False):
        try:
            # Optional TF-IDF + Logistic Regression baseline. It is reported
            # separately unless explicitly included in the final weighted score.
            model = _get_supervised_model(str(cfg.get("supervised_model_path", DATA_DIR / "models" / "verifier.joblib")))
            probs = supervised_predict(model, [pivot])
            supervised_score = _safe_float(probs[0]) if probs else None
            result["supervised_score"] = supervised_score
        except Exception as exc:
            limitations.append(f"Supervised verifier failed: {exc}")

    llm_probability = None
    llm_support_score = None
    llm_rationale = None
    if cfg.get("use_llm", False):
        if not reranked:
            result["llm_judge_status"] = "llm_judge_skipped_no_evidence"
            limitations.append("LLM-as-judge skipped because no evidence was available.")
        else:
            try:
                # The judge is constrained to the retrieved evidence. It should
                # not use external knowledge or act as a general fact checker.
                judge = judge_with_ollama(
                    text=input_text,
                    claims=claims,
                    evidences=reranked,
                    model=str(cfg.get("ollama_model", os.getenv("OLLAMA_MODEL", "llama3.1:8b"))),
                )
                if judge:
                    llm_support_score = _safe_float(judge.get("support_score"))
                    llm_probability = llm_support_score / 100.0 if llm_support_score is not None else None
                    result["llm_judge_score"] = llm_support_score
                    result["llm_judge_raw_verdict"] = judge.get("verdict")
                    result["evidence_judge_verdict"] = _evidence_judge_label(judge.get("verdict"))
                    result["llm_judge_status"] = "llm_judge_completed"
                    result["p_llm"] = llm_probability
                    llm_rationale = str(judge.get("rationale") or "")
                    result["llm_rationale"] = llm_rationale
                else:
                    result["llm_judge_status"] = "llm_judge_invalid_response"
                    limitations.append("LLM-as-judge unavailable or returned invalid JSON.")
            except Exception as exc:
                result["llm_judge_status"] = "llm_judge_unavailable"
                limitations.append(f"LLM-as-judge failed: {exc}")
    else:
        result["llm_judge_status"] = "llm_judge_not_enabled"
        limitations.append("LLM-as-judge disabled.")

    try:
        result["alignment"] = _align_claims_evidence(claims, reranked, embed_model) if reranked else []
        result["alignment_topk"] = _align_top_k(claims, reranked, embed_model, k=int(cfg.get("alignment_top_k", 2))) if reranked else []
    except Exception as exc:
        limitations.append(f"Claim-evidence alignment failed: {exc}")
        result["alignment"] = []
        result["alignment_topk"] = []

    grounded_snippets = [
        {"source": ev.source, "title": ev.title, "snippet": _best_snippet(query_text, ev.text, embed_model)}
        for ev in reranked[:3]
    ]
    result["grounded_response"] = generate_grounded_response(claims, reranked, grounded_snippets) if reranked else ""

    final_score = _weighted_final(
        result["baseline_score"],
        result["context_score"],
        supervised_score,
        llm_probability,
        cfg,
    )
    result["final_score"] = round(float(final_score), 4) if final_score is not None else None
    result["score_verdict"] = _verdict_from_score(
        result["final_score"],
        low_threshold=float(cfg.get("verdict_low_threshold", 0.45)),
        high_threshold=float(cfg.get("verdict_high_threshold", 0.60)),
    )
    result["primary_verdict"] = _primary_verdict(result["score_verdict"], result.get("evidence_judge_verdict"))
    result["verdict"] = result["primary_verdict"]
    result["evidence_relevance_label"] = _relevance_label(result["context_score"])

    result["label_bin"] = _label_to_binary(meta.get("label") or meta.get("gold_label"))
    result["rationale"] = _build_rationale(
        baseline_rationale=baseline_rationale,
        context_rationale=context_rationale,
        llm_rationale=llm_rationale,
        final_score=result["final_score"],
        scores={
            "baseline_score": result["baseline_score"],
            "context_score": result["context_score"],
            "supervised_score": supervised_score,
            "llm_support_score": llm_support_score,
        },
    )
    result["context_rationale"] = " | ".join(context_rationale) if context_rationale else "Context not calculated."
    return result
