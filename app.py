"""Streamlit demo layer for the thesis prototype.

The app intentionally stays thin: it collects inputs/configuration, calls
`src.pipeline.run_pipeline`, displays the structured output, and lets the user
download or annotate cases. The core methodology remains in the pipeline and
can run independently from Streamlit through `run_experiment.py`.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.ingest import IngestItem, get_dataset_spec, list_dataset_keys, load_dataset_items
from src.local_ingest import load_local_items
from src.pipeline import run_pipeline
from src.x_ingest import fetch_single_tweet


load_dotenv()

st.set_page_config(page_title="TFM - Probabilistic Disinformation Detection", layout="wide")

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.getenv("DATA_DIR", PROJECT_ROOT / "data"))
DATASETS_DIR = Path(os.getenv("DATASETS_DIR", DATA_DIR / "datasets"))
CASE_LOG_PATH = Path(os.getenv("CASE_LOG_PATH", DATA_DIR / "evaluation" / "case_log.json"))


@dataclass
class AppItem:
    """UI-normalized input item from manual text, X, datasets, or local files."""

    item_id: str
    text: str
    created_at: str | None
    like_count: int
    retweet_count: int
    source: str
    url: str | None
    label: str | None


def _to_app_item(item: Any, fallback_source: str = "manual") -> AppItem:
    """Convert heterogeneous ingestion objects into the app's common shape."""
    if isinstance(item, IngestItem):
        return AppItem(
            item_id=item.uid,
            text=item.text,
            created_at=item.created_at,
            like_count=0,
            retweet_count=0,
            source=item.source,
            url=item.url,
            label=item.label,
        )
    return AppItem(
        item_id=str(getattr(item, "tweet_id", getattr(item, "item_id", getattr(item, "uid", "")))),
        text=str(getattr(item, "text", "")),
        created_at=getattr(item, "created_at", None),
        like_count=int(getattr(item, "like_count", 0) or 0),
        retweet_count=int(getattr(item, "retweet_count", 0) or 0),
        source=str(getattr(item, "source", fallback_source)),
        url=getattr(item, "url", None),
        label=getattr(item, "label", None),
    )


def _manual_item(text: str) -> AppItem:
    """Wrap manual text so it can use the same pipeline path as datasets."""
    return AppItem(
        item_id="manual-1",
        text=text,
        created_at=None,
        like_count=0,
        retweet_count=0,
        source="manual",
        url=None,
        label=None,
    )


def _metadata(item: AppItem) -> Dict[str, Any]:
    """Build metadata passed to the pipeline and later exported."""
    return {
        "id": item.item_id,
        "created_at": item.created_at,
        "like_count": item.like_count,
        "retweet_count": item.retweet_count,
        "source": item.source,
        "url": item.url,
        "label": item.label,
        "gold_label": item.label,
    }


def _load_case_log(path: Path) -> list[dict]:
    """Load saved qualitative case-analysis notes."""
    if not path.exists():
        return []
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []


def _save_case_log(path: Path, cases: list[dict]) -> None:
    """Persist qualitative case-analysis notes to JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cases, ensure_ascii=False, indent=2), encoding="utf-8")


def _metric_value(value: Any) -> str | float:
    """Format metric values for compact Streamlit cards."""
    if value is None:
        return "-"
    if isinstance(value, float):
        return round(value, 4)
    return value


LABELS = {
    "score_indicates_likely_unreliable": "Score indicates likely unreliable",
    "score_indicates_uncertain": "Score is uncertain",
    "score_indicates_likely_reliable": "Score indicates likely reliable",
    "score_not_available": "Score not available",
    "retrieved_evidence_supports_claim": "Retrieved evidence supports the claim",
    "retrieved_evidence_partially_supports_claim": "Retrieved evidence partially supports the claim",
    "retrieved_evidence_does_not_support_claim": "Retrieved evidence does not support the claim",
    "retrieved_evidence_is_insufficient": "Retrieved evidence is insufficient",
    "retrieved_evidence_judge_unknown": "Retrieved evidence judge result is unknown",
    "llm_judge_not_enabled": "LLM judge not enabled",
    "llm_judge_skipped_no_evidence": "LLM judge skipped because no evidence was available",
    "llm_judge_invalid_response": "LLM judge returned invalid response",
    "llm_judge_unavailable": "LLM judge unavailable",
    "llm_judge_completed": "LLM judge completed",
}


def _label(value: Any) -> str:
    """Convert internal stable labels to readable UI text."""
    if value is None:
        return "-"
    return LABELS.get(str(value), str(value))


def _row_from_result(result: dict) -> dict:
    """Flatten one pipeline result for the summary table and downloads."""
    meta = result.get("metadata") or {}
    evidences = result.get("retrieved_evidences") or []
    return {
        "id": meta.get("id"),
        "label": meta.get("label") or meta.get("gold_label"),
        "label_bin": result.get("label_bin"),
        "source": meta.get("source"),
        "lang_detected": result.get("detected_language"),
        "translation_used": meta.get("translation_used"),
        "sentiment_label": meta.get("sentiment_label"),
        "emotion_top": meta.get("emotion_top"),
        "topic_label": meta.get("topic_label"),
        "p_reliability": result.get("baseline_score"),
        "context_score": result.get("context_score"),
        "p_supervised": result.get("supervised_score"),
        "p_llm": result.get("p_llm"),
        "llm_judge_score": result.get("llm_judge_score"),
        "p_final": result.get("final_score"),
        "score_verdict": result.get("score_verdict"),
        "evidence_judge_verdict": result.get("evidence_judge_verdict"),
        "llm_judge_status": result.get("llm_judge_status"),
        "primary_verdict": result.get("primary_verdict"),
        "evidence_relevance": result.get("evidence_relevance_label"),
        "evidence_source_type": result.get("evidence_source_type"),
        "number_of_evidences": len(evidences),
        "top_evidence_source": evidences[0].get("source") if evidences else None,
        "likes": meta.get("like_count", 0),
        "retweets": meta.get("retweet_count", 0),
        "text": result.get("original_text"),
        "pivot_en": result.get("pivot_text"),
        "claims": result.get("extracted_claims"),
        "rationale": result.get("rationale"),
        "limitations": " | ".join(result.get("limitations") or []),
    }


def _compute_metrics(df: pd.DataFrame, score_col: str, threshold: float) -> dict:
    """Compute simple binary metrics for labeled rows shown in the UI."""
    labeled = df[df["label_bin"].notna()].copy()
    if labeled.empty or score_col not in labeled.columns:
        return {"n": 0, "accuracy": None, "precision": None, "recall": None, "f1": None}
    labeled = labeled[labeled[score_col].notna()].copy()
    if labeled.empty:
        return {"n": 0, "accuracy": None, "precision": None, "recall": None, "f1": None}

    y_true = labeled["label_bin"].astype(int).tolist()
    y_pred = (labeled[score_col].astype(float) >= threshold).astype(int).tolist()
    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
    tn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 0)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 0)
    total = tp + tn + fp + fn
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "n": total,
        "accuracy": (tp + tn) / total if total else None,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def _show_evidence(title: str, items: list[dict]) -> None:
    """Render evidence lists with source, title, similarity, snippet, and URL."""
    st.write(f"**{title}**")
    if not items:
        st.caption("-")
        return
    for ev in items:
        st.markdown(f"- **{ev.get('source')}** · *{ev.get('title')}* · sim={ev.get('score')}")
        if ev.get("snippet"):
            st.write(ev["snippet"])
        if ev.get("url"):
            st.caption(ev["url"])


def _display_detail(result: dict) -> None:
    """Render the full inspectable output for one selected case."""
    meta = result.get("metadata") or {}
    c1, c2 = st.columns(2)
    with c1:
        st.metric("p_reliability", _metric_value(result.get("baseline_score")))
        st.metric("context_score", _metric_value(result.get("context_score")))
        if result.get("supervised_score") is not None:
            st.metric("p_supervised", _metric_value(result.get("supervised_score")))
        if result.get("p_llm") is not None:
            st.metric("p_llm", _metric_value(result.get("p_llm")))
        st.metric("p_final", _metric_value(result.get("final_score")))
        st.metric("Primary verdict", _label(result.get("primary_verdict")))
        st.caption(f"Score verdict: {_label(result.get('score_verdict'))}")
        st.caption(f"Evidence judge: {_label(result.get('evidence_judge_verdict'))}")
        st.caption(f"LLM status: {_label(result.get('llm_judge_status'))}")

        st.write("**Text original**")
        st.write(result.get("original_text") or "-")
        st.write("**Claims extracted**")
        st.write(result.get("extracted_claims") or "-")
        st.write("**Rationale**")
        st.write(result.get("rationale") or "-")
        if result.get("llm_rationale"):
            st.write("**LLM rationale**")
            st.write(result["llm_rationale"])
        st.write("**Context rationale**")
        st.write(result.get("context_rationale") or "-")

        st.write("**Claim -> top evidence**")
        for item in result.get("alignment_topk") or []:
            st.markdown(f"- **Claim:** {item['claim']}")
            for ev in item.get("evidences", []):
                st.markdown(f"  - **{ev.get('source')}** · *{ev.get('title')}* · sim={ev.get('score')}")
                if ev.get("url"):
                    st.caption(ev["url"])

        st.write("**Grounded response**")
        st.write(result.get("grounded_response") or "-")

    with c2:
        st.write("**Pivot text**")
        st.write(result.get("pivot_text") or "-")
        st.write("**Metadata**")
        st.json(
            {
                "id": meta.get("id"),
                "created_at": meta.get("created_at"),
                "source": meta.get("source"),
                "url": meta.get("url"),
                "label": meta.get("label"),
                "label_bin": result.get("label_bin"),
                "lang_detected": result.get("detected_language"),
                "translation_used": meta.get("translation_used"),
                "translation_mode": meta.get("translation_mode"),
                "hashtags": meta.get("hashtags"),
                "mentions": meta.get("mentions"),
                "url_domains": meta.get("url_domains"),
                "url_categories": meta.get("url_categories"),
                "url_count": meta.get("url_count"),
                "emoji_count": meta.get("emoji_count"),
                "sentiment_label": meta.get("sentiment_label"),
                "sentiment_score": meta.get("sentiment_score"),
                "emotion_top": meta.get("emotion_top"),
                "emotion_counts": meta.get("emotion_counts"),
                "topic_label": meta.get("topic_label"),
                "entities": meta.get("entities"),
                "evidence_source_type": result.get("evidence_source_type"),
                "evidence_relevance": result.get("evidence_relevance_label"),
                "llm_judge_status": result.get("llm_judge_status"),
                "llm_judge_raw_verdict": result.get("llm_judge_raw_verdict"),
                "evidence_judge_verdict": result.get("evidence_judge_verdict"),
            }
        )

    _show_evidence("Reranked evidence", result.get("retrieved_evidences") or [])
    _show_evidence("Local evidence", result.get("local_evidence") or [])
    _show_evidence("External evidence", result.get("external_evidence") or [])

    limitations = result.get("limitations") or []
    if limitations:
        st.write("**Limitations**")
        for limitation in limitations:
            st.write(f"- {limitation}")


if "results" not in st.session_state:
    st.session_state.results = []
if "case_log" not in st.session_state:
    st.session_state.case_log = _load_case_log(CASE_LOG_PATH)

st.title("Probabilistic Disinformation Detection")
st.caption("Local research prototype for reproducible experiments and discussion, not a production fact-checking system.")

with st.sidebar:
    st.header("Input")
    input_mode = st.selectbox(
        "Source",
        options=["manual", "x_single", "dataset", "local_file"],
        format_func={
            "manual": "Manual text",
            "x_single": "X single tweet",
            "dataset": "Dataset/sample",
            "local_file": "Local file",
        }.get,
        index=0,
    )

    manual_text = ""
    tweet_ref = ""
    local_path = "data/mock_tweets.jsonl"
    dataset_key = None
    dataset_split = None

    if input_mode == "manual":
        manual_text = st.text_area("Text", height=140)
    elif input_mode == "x_single":
        st.caption("Optional demo mode. Cache should stay enabled to avoid repeated live calls.")
        tweet_ref = st.text_input("Tweet URL or ID")
    elif input_mode == "local_file":
        local_path = st.text_input("Local path", value=local_path)
    else:
        dataset_keys = list_dataset_keys()
        dataset_key = st.selectbox("Dataset", dataset_keys, format_func=lambda k: get_dataset_spec(k).label)
        dataset_split = st.selectbox("Split", get_dataset_spec(dataset_key).splits)

    max_items = st.number_input("Items to analyze", min_value=1, max_value=50, value=1 if input_mode in {"manual", "x_single"} else 5)
    use_cache = st.checkbox("Use X cache", value=True, disabled=input_mode != "x_single")

    st.header("Evidence")
    use_local_evidence = st.checkbox("Local evidence", value=os.getenv("USE_EVIDENCE", "1") == "1")
    evidence_top_k = st.number_input("Evidence top K", min_value=1, max_value=5, value=int(os.getenv("EVIDENCE_TOP_K", "3")))
    use_external = st.checkbox("External OSINT", value=os.getenv("USE_EXTERNAL", "0") == "1")
    with st.expander("External sources", expanded=False):
        external_top_k = st.number_input("External top K", min_value=1, max_value=5, value=int(os.getenv("EXTERNAL_TOP_K", "2")))
        external_cache = st.checkbox("External cache", value=os.getenv("EXTERNAL_CACHE", "1") == "1")
        auto_offline = st.checkbox("Auto-disable when offline", value=os.getenv("AUTO_OFFLINE", "1") == "1")
        use_wikipedia = st.checkbox("Wikipedia", value=os.getenv("USE_WIKIPEDIA", "1") == "1", disabled=not use_external)
        use_wikidata = st.checkbox("Wikidata", value=os.getenv("USE_WIKIDATA", "0") == "1", disabled=not use_external)
        use_newsapi = st.checkbox("NewsAPI", value=os.getenv("USE_NEWSAPI", "0") == "1", disabled=not use_external)
        use_factcheck = st.checkbox("FactCheck Tools", value=os.getenv("USE_FACTCHECK", "0") == "1", disabled=not use_external)

    st.header("Scoring")
    baseline_weight = st.number_input("Baseline weight", min_value=0.0, max_value=1.0, value=0.5, step=0.1)
    context_weight = st.number_input("Context weight", min_value=0.0, max_value=1.0, value=0.3, step=0.1)
    verdict_low_threshold = st.slider("Unreliable threshold", min_value=0.05, max_value=0.60, value=0.45, step=0.05)
    verdict_high_threshold = st.slider("Reliable threshold", min_value=0.40, max_value=0.95, value=0.60, step=0.05)

    use_supervised = st.checkbox("Supervised baseline (TF-IDF + LogReg)", value=os.getenv("USE_SUPERVISED", "0") == "1")
    supervised_path = st.text_input("Supervised model path", value=os.getenv("SUPERVISED_MODEL_PATH", "data/models/verifier.joblib"), disabled=not use_supervised)
    use_supervised_for_metrics = st.checkbox("Use supervised score for metrics", value=False, disabled=not use_supervised)

    use_llm = st.checkbox("Ollama LLM-as-judge", value=os.getenv("USE_LLM", "0") == "1")
    ollama_model = st.text_input("Ollama model", value=os.getenv("OLLAMA_MODEL", "llama3.1:8b"), disabled=not use_llm)

    st.header("Preprocessing")
    translation_mode = st.selectbox("Translation", options=["off", "google", "marian"], index=["off", "google", "marian"].index(os.getenv("TRANSLATION_MODE", "off") if os.getenv("TRANSLATION_MODE", "off") in {"off", "google", "marian"} else "off"))
    os.environ["TRANSLATION_MODE"] = translation_mode
    os.environ["KEEP_HASHTAGS"] = "1" if st.checkbox("Keep hashtags", value=os.getenv("KEEP_HASHTAGS", "0") == "1") else "0"
    os.environ["KEEP_MENTIONS"] = "1" if st.checkbox("Keep mentions", value=os.getenv("KEEP_MENTIONS", "0") == "1") else "0"
    os.environ["KEEP_EMOJIS"] = "1" if st.checkbox("Keep emojis", value=os.getenv("KEEP_EMOJIS", "0") == "1") else "0"

    st.header("Analysis")
    use_linguistic = st.checkbox("Linguistic analysis", value=os.getenv("USE_LINGUISTIC", "1") == "1")
    topic_k = st.slider("Topic count", min_value=2, max_value=5, value=int(os.getenv("TOPIC_K", "3")), disabled=not use_linguistic)
    eval_threshold = st.slider("Evaluation threshold", min_value=0.05, max_value=0.95, value=float(os.getenv("EVAL_THRESHOLD", "0.5")), step=0.05)

    run = st.button("Analyze", type="primary")

if run:
    try:
        # All input modes are normalized to AppItem so the analysis path below
        # stays identical for manual text, X, local files, and datasets.
        if input_mode == "manual":
            items = [_manual_item(manual_text)]
        elif input_mode == "x_single":
            items = [_to_app_item(item, "x") for item in fetch_single_tweet(tweet_ref, use_cache=use_cache)]
        elif input_mode == "local_file":
            items = [_to_app_item(item, "local") for item in load_local_items(Path(local_path), max_items=int(max_items))]
        else:
            items = [_to_app_item(item, "dataset") for item in load_dataset_items(DATASETS_DIR, dataset_key, dataset_split, max_items=int(max_items))]
    except Exception as exc:
        st.error(f"Input error: {exc}")
        st.stop()

    config = {
        # The UI exposes research toggles, but the pipeline owns the behavior
        # and records disabled/failed optional modules as limitations.
        "use_local_evidence": use_local_evidence,
        "evidence_top_k": int(evidence_top_k),
        "use_external": use_external,
        "external_top_k": int(external_top_k),
        "external_cache": external_cache,
        "auto_offline": auto_offline,
        "use_wikipedia": use_wikipedia,
        "use_wikidata": use_wikidata,
        "use_newsapi": use_newsapi,
        "use_factcheck": use_factcheck,
        "baseline_weight": baseline_weight,
        "context_weight": context_weight,
        "verdict_low_threshold": verdict_low_threshold,
        "verdict_high_threshold": verdict_high_threshold,
        "use_supervised": use_supervised,
        "supervised_model_path": supervised_path,
        "include_supervised_in_final": False,
        "use_llm": use_llm,
        "ollama_model": ollama_model,
        "include_llm_in_final": True,
        "use_linguistic": use_linguistic,
        "topic_k": int(topic_k),
    }

    st.session_state.results = [
        run_pipeline(item.text, source=item.source, metadata=_metadata(item), config=config)
        for item in items[: int(max_items)]
    ]

results = st.session_state.results

if not results:
    st.info("Choose an input source and click Analyze.")
    st.stop()

rows = [_row_from_result(result) for result in results]
df = pd.DataFrame(rows)

st.subheader("Results")
if df["label_bin"].notna().any():
    score_col = "p_supervised" if use_supervised_for_metrics and "p_supervised" in df.columns and df["p_supervised"].notna().any() else "p_final"
    metrics = _compute_metrics(df, score_col=score_col, threshold=eval_threshold)
    st.caption(f"Metric score: {score_col} | threshold={eval_threshold:.2f} | labeled N={metrics['n']}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("accuracy", _metric_value(metrics["accuracy"]))
    c2.metric("precision", _metric_value(metrics["precision"]))
    c3.metric("recall", _metric_value(metrics["recall"]))
    c4.metric("f1", _metric_value(metrics["f1"]))

show_cols = [
    "id",
    "label",
    "source",
    "lang_detected",
    "sentiment_label",
    "emotion_top",
    "p_reliability",
    "context_score",
    "p_supervised",
    "p_llm",
    "llm_judge_score",
    "p_final",
    "score_verdict",
    "evidence_judge_verdict",
    "llm_judge_status",
    "primary_verdict",
    "evidence_relevance",
    "evidence_source_type",
    "number_of_evidences",
    "text",
]
show_cols = [col for col in show_cols if col in df.columns and not df[col].isna().all()]
st.dataframe(df[show_cols], use_container_width=True, height=420)

st.download_button(
    "Download results CSV",
    data=df.to_csv(index=False).encode("utf-8"),
    file_name="tfm_results.csv",
    mime="text/csv",
)
st.download_button(
    "Download full results JSON",
    data=json.dumps(results, ensure_ascii=False, indent=2).encode("utf-8"),
    file_name="tfm_results.json",
    mime="application/json",
)

st.subheader("Detailed inspection")
selected_idx = st.selectbox(
    "Select case",
    options=list(range(len(results))),
    format_func=lambda i: str((results[i].get("metadata") or {}).get("id") or i),
)
selected = results[int(selected_idx)]
_display_detail(selected)

st.subheader("Qualitative case analysis")
case_log = st.session_state.case_log or []
case_category = st.selectbox(
    "Category",
    options=[
        "correct",
        "false positive",
        "false negative",
        "insufficient evidence",
        "conflicting evidence",
        "linguistic ambiguity",
        "source bias",
        "other",
    ],
)
case_notes = st.text_area("Notes", height=100)
if st.button("Save case"):
    meta = selected.get("metadata") or {}
    entry = {
        "id": meta.get("id"),
        "text": selected.get("original_text"),
        "label": meta.get("label") or meta.get("gold_label"),
            "primary_verdict": selected.get("primary_verdict"),
            "score_verdict": selected.get("score_verdict"),
            "evidence_judge_verdict": selected.get("evidence_judge_verdict"),
            "llm_judge_status": selected.get("llm_judge_status"),
        "category": case_category,
        "notes": case_notes,
        "scores": {
            "p_reliability": selected.get("baseline_score"),
            "context_score": selected.get("context_score"),
            "p_supervised": selected.get("supervised_score"),
            "p_llm": selected.get("p_llm"),
            "llm_judge_score": selected.get("llm_judge_score"),
            "p_final": selected.get("final_score"),
        },
        "limitations": selected.get("limitations") or [],
    }
    case_log.append(entry)
    _save_case_log(CASE_LOG_PATH, case_log)
    st.session_state.case_log = case_log
    st.success(f"Saved case to {CASE_LOG_PATH}")

if case_log:
    st.write(f"Saved cases: {len(case_log)}")
    counts: dict[str, int] = {}
    for case in case_log:
        category = case.get("category", "other")
        counts[category] = counts.get(category, 0) + 1
    st.json(counts)
    st.download_button(
        "Download case log JSON",
        data=json.dumps(case_log, ensure_ascii=False, indent=2).encode("utf-8"),
        file_name="case_log.json",
        mime="application/json",
    )
