"""Optional X/Twitter ingestion helpers.

The reproducible experiment path does not require X API access. Single tweet
lookup is kept for Streamlit demos and cached by default to avoid repeated live
calls. Recent search remains as a helper for legacy/manual use, but it is not
part of the main UI flow.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import requests


@dataclass
class TweetItem:
    """Normalized tweet fields consumed by the app/pipeline metadata layer."""

    tweet_id: str
    text: str
    created_at: Optional[str]
    like_count: int
    retweet_count: int


CACHE_DIR = Path(".cache")
CACHE_DIR.mkdir(exist_ok=True)


def _cache_path(query: str, max_results: int) -> Path:
    """Build a filesystem-safe cache path for X API responses."""
    safe = "".join(ch if ch.isalnum() else "_" for ch in query)[:80]
    return CACHE_DIR / f"x_recent_{safe}_{max_results}.json"


def _load_cache(path: Path, ttl_seconds: int) -> Optional[dict]:
    """Load a fresh cache entry or return None when missing/expired."""
    if not path.exists():
        return None
    age = time.time() - path.stat().st_mtime
    if age > ttl_seconds:
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _save_cache(path: Path, payload: dict) -> None:
    """Write a raw X API payload to the local cache."""
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _from_payload(payload: dict) -> List[TweetItem]:
    """Convert X API JSON payloads into normalized TweetItem objects."""
    out: List[TweetItem] = []
    data = payload.get("data", [])
    if isinstance(data, dict):
        data = [data]
    for t in data:
        pm = t.get("public_metrics", {}) or {}
        out.append(
            TweetItem(
                tweet_id=str(t.get("id")),
                text=t.get("text", ""),
                created_at=t.get("created_at"),
                like_count=int(pm.get("like_count", 0)),
                retweet_count=int(pm.get("retweet_count", 0)),
            )
        )
    return out


def _extract_tweet_id(text: str) -> Optional[str]:
    """Accept either a numeric tweet ID or a full status URL."""
    if not text:
        return None
    t = text.strip()
    if t.isdigit():
        return t
    parts = t.split("/")
    for i, part in enumerate(parts):
        if part == "status" and i + 1 < len(parts):
            cand = parts[i + 1]
            return "".join(ch for ch in cand if ch.isdigit())
    return None


def _live_tweet_lookup(tweet_ref: str, use_cache: bool) -> List[TweetItem]:
    """Fetch one tweet from the X API v2 lookup endpoint."""
    token = os.getenv("X_BEARER_TOKEN", "").strip()
    if not token:
        raise RuntimeError("Missing X_BEARER_TOKEN in the environment (.env).")

    tweet_id = _extract_tweet_id(tweet_ref or "")
    if not tweet_id:
        raise RuntimeError("Could not extract tweet_id. Use a numeric ID or full URL.")

    ttl = int(os.getenv("X_CACHE_TTL_SECONDS", "86400"))
    cpath = _cache_path(f"tweet_{tweet_id}", 1)

    if use_cache:
        cached = _load_cache(cpath, ttl_seconds=ttl)
        if cached:
            return _from_payload(cached)

    url = f"https://api.x.com/2/tweets/{tweet_id}"
    headers = {"Authorization": f"Bearer {token}"}
    params = {"tweet.fields": "created_at,public_metrics,lang"}

    r = requests.get(url, headers=headers, params=params, timeout=30)
    if r.status_code != 200:
        raise RuntimeError(f"X API error {r.status_code}: {r.text}")

    payload = r.json()
    if use_cache:
        _save_cache(cpath, payload)

    return _from_payload(payload)


def _live_recent_search(query: str, max_results: int, use_cache: bool) -> List[TweetItem]:
    """Fetch recent-search results from X API v2 when explicitly used."""
    token = os.getenv("X_BEARER_TOKEN", "").strip()
    if not token:
        raise RuntimeError("Missing X_BEARER_TOKEN in the environment (.env).")

    ttl = int(os.getenv("X_CACHE_TTL_SECONDS", "86400"))
    cpath = _cache_path(query, max_results)

    if use_cache:
        cached = _load_cache(cpath, ttl_seconds=ttl)
        if cached:
            return _from_payload(cached)

    url = "https://api.x.com/2/tweets/search/recent"
    headers = {"Authorization": f"Bearer {token}"}
    params = {
        "query": query,
        "max_results": max_results,
        "tweet.fields": "created_at,public_metrics,lang",
    }

    r = requests.get(url, headers=headers, params=params, timeout=30)
    if r.status_code != 200:
        raise RuntimeError(f"X API error {r.status_code}: {r.text}")

    payload = r.json()
    if use_cache:
        _save_cache(cpath, payload)

    return _from_payload(payload)


def _mock_search(query: str, max_results: int) -> List[TweetItem]:
    """Load local tweet fixtures for offline demos."""
    path = Path("data/mock_tweets.jsonl")
    if not path.exists():
        raise RuntimeError("Missing data/mock_tweets.jsonl fixtures for mock mode.")

    out: List[TweetItem] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            out.append(
                TweetItem(
                    tweet_id=str(obj.get("tweet_id")),
                    text=obj.get("text", ""),
                    created_at=obj.get("created_at"),
                    like_count=int(obj.get("like_count", 0)),
                    retweet_count=int(obj.get("retweet_count", 0)),
                )
            )

    return out[:max_results]


def search_recent(query: str, max_results: int = 10, mode: str = "mock", use_cache: bool = True) -> List[TweetItem]:
    """Legacy recent-search helper retained for manual experiments."""
    mode = (mode or "mock").lower()

    if mode == "live":
        # X recent-search endpoints commonly expect at least 10 results.
        max_results = max(10, int(max_results))
        return _live_recent_search(query=query, max_results=max_results, use_cache=use_cache)

    # mock
    return _mock_search(query=query, max_results=int(max_results))


def fetch_single_tweet(tweet_ref: str, use_cache: bool = True) -> List[TweetItem]:
    """Public helper used by Streamlit's single-tweet demo mode."""
    return _live_tweet_lookup(tweet_ref, use_cache=use_cache)
