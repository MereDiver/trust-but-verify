"""Optional external OSINT retrieval adapters.

These functions are disabled by default in the reproducible experiment path.
When enabled, they use small result counts and local JSON caches so Streamlit
reruns do not repeatedly call external services.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Dict, List

import requests

USER_AGENT = os.getenv("OSINT_USER_AGENT", "disinfo-tfm/1.0 (contact: local)")


CACHE_DIR = Path(".cache")
CACHE_DIR.mkdir(exist_ok=True)


def _cache_key(prefix: str, query: str, extra: str = "") -> Path:
    """Create a stable cache filename for an external lookup."""
    raw = f"{prefix}:{query}:{extra}"
    h = hashlib.md5(raw.encode("utf-8")).hexdigest()
    return CACHE_DIR / f"{prefix}_{h}.json"


def _load_cache(path: Path) -> Dict:
    """Load cached API results, returning an empty dict if unavailable."""
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_cache(path: Path, payload: Dict) -> None:
    """Persist API results for reproducible reruns and lower API usage."""
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def fetch_wikipedia(query: str, max_results: int = 3, use_cache: bool = True) -> List[Dict]:
    """Fetch short introductory extracts from Wikipedia search results."""
    if not query.strip():
        return []

    cache_path = _cache_key("wiki", query, str(max_results))
    if use_cache:
        cached = _load_cache(cache_path)
        if cached:
            return cached.get("items", [])

    search_url = "https://en.wikipedia.org/w/api.php"
    params = {
        "action": "query",
        "list": "search",
        "srsearch": query,
        "srlimit": max_results,
        "format": "json",
    }
    r = requests.get(search_url, params=params, timeout=20, headers={"User-Agent": USER_AGENT})
    r.raise_for_status()
    data = r.json()
    results = data.get("query", {}).get("search", [])

    items: List[Dict] = []
    for res in results:
        title = res.get("title")
        if not title:
            continue
        page_params = {
            "action": "query",
            "prop": "extracts",
            "exintro": 1,
            "explaintext": 1,
            "titles": title,
            "format": "json",
        }
        page_r = requests.get(search_url, params=page_params, timeout=20, headers={"User-Agent": USER_AGENT})
        page_r.raise_for_status()
        page_data = page_r.json()
        pages = page_data.get("query", {}).get("pages", {})
        page = next(iter(pages.values()), {})
        extract = page.get("extract", "") or ""
        pageid = page.get("pageid")
        url = f"https://en.wikipedia.org/?curid={pageid}" if pageid else ""
        items.append(
            {
                "id": str(pageid or title),
                "title": str(title),
                "url": url,
                "source": "wikipedia",
                "text": extract,
            }
        )

    if use_cache:
        _save_cache(cache_path, {"items": items})
    return items


def fetch_wikidata(query: str, max_results: int = 3, use_cache: bool = True) -> List[Dict]:
    """Fetch entity labels and descriptions from Wikidata."""
    if not query.strip():
        return []

    cache_path = _cache_key("wikidata", query, str(max_results))
    if use_cache:
        cached = _load_cache(cache_path)
        if cached:
            return cached.get("items", [])

    url = "https://www.wikidata.org/w/api.php"
    params = {
        "action": "wbsearchentities",
        "search": query,
        "language": "en",
        "format": "json",
        "limit": max_results,
    }
    r = requests.get(url, params=params, timeout=20, headers={"User-Agent": USER_AGENT})
    r.raise_for_status()
    data = r.json()

    items: List[Dict] = []
    for res in data.get("search", []):
        qid = res.get("id")
        label = res.get("label", "")
        desc = res.get("description", "")
        url = f"https://www.wikidata.org/wiki/{qid}" if qid else ""
        items.append(
            {
                "id": str(qid or label),
                "title": str(label),
                "url": url,
                "source": "wikidata",
                "text": str(desc),
            }
        )

    if use_cache:
        _save_cache(cache_path, {"items": items})
    return items


def fetch_newsapi(query: str, max_results: int = 3, use_cache: bool = True) -> List[Dict]:
    """Fetch optional NewsAPI articles when `NEWS_API_KEY` is configured."""
    api_key = os.getenv("NEWS_API_KEY", "").strip()
    if not api_key or not query.strip():
        return []

    cache_path = _cache_key("newsapi", query, str(max_results))
    if use_cache:
        cached = _load_cache(cache_path)
        if cached:
            return cached.get("items", [])

    url = "https://newsapi.org/v2/everything"
    params = {
        "q": query,
        "pageSize": max_results,
        "language": "en",
        "sortBy": "relevancy",
        "apiKey": api_key,
    }
    r = requests.get(url, params=params, timeout=20, headers={"User-Agent": USER_AGENT})
    r.raise_for_status()
    data = r.json()

    items: List[Dict] = []
    for art in data.get("articles", []):
        title = art.get("title", "")
        text = art.get("description") or art.get("content") or ""
        url = art.get("url", "")
        items.append(
            {
                "id": url or title,
                "title": title,
                "url": url,
                "source": "newsapi",
                "text": text,
            }
        )

    if use_cache:
        _save_cache(cache_path, {"items": items})
    return items


def fetch_factcheck(query: str, max_results: int = 3, use_cache: bool = True) -> List[Dict]:
    """Fetch optional Google Fact Check Tools claims when configured."""
    api_key = os.getenv("FACTCHECK_API_KEY", "").strip()
    if not api_key or not query.strip():
        return []

    cache_path = _cache_key("factcheck", query, str(max_results))
    if use_cache:
        cached = _load_cache(cache_path)
        if cached:
            return cached.get("items", [])

    url = "https://factchecktools.googleapis.com/v1alpha1/claims:search"
    params = {
        "query": query,
        "pageSize": max_results,
        "key": api_key,
    }
    r = requests.get(url, params=params, timeout=20, headers={"User-Agent": USER_AGENT})
    r.raise_for_status()
    data = r.json()

    items: List[Dict] = []
    for claim in data.get("claims", []):
        text = claim.get("text", "")
        reviews = claim.get("claimReview", []) or []
        review = reviews[0] if reviews else {}
        publisher = review.get("publisher", {}).get("name", "")
        url = review.get("url", "")
        title = review.get("title", "")
        items.append(
            {
                "id": url or text,
                "title": title or text[:80],
                "url": url,
                "source": f"factcheck:{publisher}" if publisher else "factcheck",
                "text": text,
            }
        )

    if use_cache:
        _save_cache(cache_path, {"items": items})
    return items
