"""Command-line runner for reproducible local experiments.

The script runs `run_pipeline` over a selected dataset, local input file, or one
manual text and writes stable "latest" artifacts plus timestamped archive files:

- `outputs/results.csv`: compact table for thesis metrics and inspection.
- `outputs/case_log.json`: full per-case pipeline outputs plus configuration.
- `outputs/results_YYYYMMDD_HHMMSS.csv`: archived CSV for the run.
- `outputs/case_log_YYYYMMDD_HHMMSS.json`: archived JSON for the run.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from dotenv import load_dotenv
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from src.ingest import load_dataset_items
from src.local_ingest import load_local_items
from src.pipeline import run_pipeline


PROJECT_ROOT = Path(__file__).resolve().parent
DATASETS_DIR = PROJECT_ROOT / "data" / "datasets"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


load_dotenv()


@dataclass
class ManualItem:
    """Small adapter so manual CLI text behaves like dataset items."""

    uid: str
    text: str
    label: Optional[str]
    source: str = "manual"
    url: Optional[str] = None
    created_at: Optional[str] = None
    like_count: int = 0
    retweet_count: int = 0


def label_to_binary(label: Optional[str]) -> Optional[int]:
    """Normalize labels for accuracy/precision/recall/F1 computation."""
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


def _env_bool(name: str, default: bool = False) -> bool:
    """Read a boolean option from .env-style values."""
    raw = str(default).lower()
    value = str(os.getenv(name, raw)).strip().lower()
    return value in {"1", "true", "yes", "on"}


def _metadata_from_item(item: Any, source: str) -> Dict[str, Any]:
    """Extract common metadata fields from heterogeneous dataset item objects."""
    return {
        "id": getattr(item, "uid", getattr(item, "item_id", getattr(item, "tweet_id", ""))),
        "source": getattr(item, "source", source),
        "url": getattr(item, "url", None),
        "created_at": getattr(item, "created_at", None),
        "label": getattr(item, "label", None),
        "gold_label": getattr(item, "label", None),
        "like_count": int(getattr(item, "like_count", 0) or 0),
        "retweet_count": int(getattr(item, "retweet_count", 0) or 0),
    }


def _load_items(args: argparse.Namespace) -> List[Any]:
    """Load experiment cases from manual text, file, custom input, or dataset."""
    if args.text:
        return [ManualItem(uid=args.id, text=args.text, label=args.gold_label)]
    if args.text_file:
        text = Path(args.text_file).read_text(encoding="utf-8").strip()
        return [ManualItem(uid=args.id, text=text, label=args.gold_label)]
    if args.input_file:
        return load_local_items(Path(args.input_file), max_items=args.max_items)
    return load_dataset_items(DATASETS_DIR, key=args.dataset, split=args.split, max_items=args.max_items)


def _row_from_result(result: Dict[str, Any], threshold: float) -> Dict[str, Any]:
    """Flatten one pipeline result into the CSV schema."""
    meta = result.get("metadata") or {}
    evidences = result.get("retrieved_evidences") or []
    final_score = result.get("final_score")
    return {
        "id": meta.get("id"),
        "text": result.get("original_text"),
        "gold_label": meta.get("gold_label") or meta.get("label"),
        "final_score": final_score,
        "binary_prediction": int(final_score >= threshold) if final_score is not None else None,
        "baseline_score": result.get("baseline_score"),
        "context_score": result.get("context_score"),
        "supervised_score": result.get("supervised_score"),
        "llm_judge_score": result.get("llm_judge_score"),
        "score_verdict": result.get("score_verdict"),
        "evidence_judge_verdict": result.get("evidence_judge_verdict"),
        "llm_judge_status": result.get("llm_judge_status"),
        "primary_verdict": result.get("primary_verdict"),
        "evidence_relevance": result.get("evidence_relevance_label"),
        "number_of_evidences": len(evidences),
        "top_evidence_source": evidences[0].get("source") if evidences else None,
        "rationale": result.get("rationale"),
        "limitations": " | ".join(result.get("limitations") or []),
    }


def _compute_metrics(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute binary metrics when gold labels and predictions are available."""
    y_true: List[int] = []
    y_pred: List[int] = []
    for row in rows:
        gold = label_to_binary(row.get("gold_label"))
        pred = row.get("binary_prediction")
        if gold is None or pred is None:
            continue
        y_true.append(gold)
        y_pred.append(int(pred))

    if not y_true:
        return {"labeled_cases": 0, "accuracy": None, "precision": None, "recall": None, "f1": None}

    return {
        "labeled_cases": len(y_true),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }


def main() -> None:
    """Parse CLI options, run the pipeline, and export reproducible outputs."""
    parser = argparse.ArgumentParser(description="Run a reproducible local M3 experiment.")
    parser.add_argument("--dataset", default="liar")
    parser.add_argument("--split", default="valid")
    parser.add_argument("--input-file", default=None)
    parser.add_argument("--text", default=None)
    parser.add_argument("--text-file", default=None)
    parser.add_argument("--id", default="manual-1")
    parser.add_argument("--gold-label", default=None)
    parser.add_argument("--max-items", type=int, default=20)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--verdict-low-threshold", type=float, default=0.45)
    parser.add_argument("--verdict-high-threshold", type=float, default=0.60)
    parser.add_argument("--no-evidence", action="store_true")
    parser.add_argument("--use-external", action="store_true", help="Legacy alias for --use-external-osint.")
    parser.add_argument("--use-external-osint", action="store_true", help="Enable optional external OSINT evidence retrieval.")
    parser.add_argument("--external-top-k", type=int, default=int(os.getenv("EXTERNAL_TOP_K", "2")))
    parser.add_argument("--no-external-cache", action="store_true")
    parser.add_argument("--no-auto-offline", action="store_true")
    parser.add_argument("--use-supervised", action="store_true")
    parser.add_argument("--use-llm", action="store_true")
    parser.add_argument("--ollama-model", default="llama3.1:8b")
    args = parser.parse_args()

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    items = _load_items(args)
    use_external_osint = bool(args.use_external_osint or args.use_external)
    config = {
        "use_local_evidence": not args.no_evidence,
        "use_external": use_external_osint,
        "external_top_k": int(args.external_top_k),
        "external_cache": not args.no_external_cache,
        "auto_offline": not args.no_auto_offline,
        "use_wikipedia": _env_bool("USE_WIKIPEDIA", True),
        "use_wikidata": _env_bool("USE_WIKIDATA", False),
        "use_newsapi": _env_bool("USE_NEWSAPI", False),
        "use_factcheck": _env_bool("USE_FACTCHECK", False),
        "use_supervised": args.use_supervised,
        "use_llm": args.use_llm,
        "ollama_model": args.ollama_model,
        "use_linguistic": False,
        "baseline_weight": 0.5,
        "context_weight": 0.3,
        "llm_weight": 0.2,
        "verdict_low_threshold": args.verdict_low_threshold,
        "verdict_high_threshold": args.verdict_high_threshold,
        "include_supervised_in_final": False,
        "include_llm_in_final": True,
    }

    results: List[Dict[str, Any]] = []
    for item in items:
        source = getattr(item, "source", "local")
        results.append(
            run_pipeline(
                input_text=item.text,
                source=source,
                metadata=_metadata_from_item(item, source),
                config=config,
            )
        )

    rows = [_row_from_result(result, threshold=args.threshold) for result in results]
    metrics = _compute_metrics(rows)

    results_path = OUTPUTS_DIR / "results.csv"
    case_log_path = OUTPUTS_DIR / "case_log.json"
    archived_results_path = OUTPUTS_DIR / f"results_{run_timestamp}.csv"
    archived_case_log_path = OUTPUTS_DIR / f"case_log_{run_timestamp}.json"

    results_df = pd.DataFrame(rows)
    results_df.to_csv(results_path, index=False)
    results_df.to_csv(archived_results_path, index=False)

    case_log = {
        "run_timestamp": run_timestamp,
        "config": {
            "dataset": args.dataset,
            "split": args.split,
            "input_file": args.input_file,
            "text": args.text,
            "text_file": args.text_file,
            "max_items": args.max_items,
            "threshold": args.threshold,
            "verdict_low_threshold": args.verdict_low_threshold,
            "verdict_high_threshold": args.verdict_high_threshold,
            **config,
        },
        "metrics": metrics,
        "cases": results,
    }
    for path in (case_log_path, archived_case_log_path):
        path.write_text(
            json.dumps(
                case_log,
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    print(f"Wrote {results_path}")
    print(f"Wrote {case_log_path}")
    print(f"Wrote {archived_results_path}")
    print(f"Wrote {archived_case_log_path}")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
