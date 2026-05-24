"""Text cleaning, language detection, and optional English pivot translation."""

from __future__ import annotations

import re
import os
from functools import lru_cache
from urllib.parse import urlparse
from dataclasses import dataclass
from typing import Optional, List

from langdetect import detect, LangDetectException
from deep_translator import GoogleTranslator


URL_RE = re.compile(r"https?://\S+")
HASHTAG_RE = re.compile(r"(?<!\w)#([A-Za-z0-9_]+)")
MENTION_RE = re.compile(r"(?<!\w)@([A-Za-z0-9_]+)")
EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF]")
WS_RE = re.compile(r"\s+")

NEWS_DOMAINS = {
    "bbc.co.uk",
    "bbc.com",
    "nytimes.com",
    "reuters.com",
    "apnews.com",
    "theguardian.com",
    "elpais.com",
    "lemonde.fr",
    "dw.com",
}

SOCIAL_DOMAINS = {
    "twitter.com",
    "x.com",
    "facebook.com",
    "instagram.com",
    "tiktok.com",
    "youtube.com",
    "youtu.be",
    "reddit.com",
}

BLOG_DOMAINS = {
    "medium.com",
    "blogspot.com",
    "wordpress.com",
    "substack.com",
}


@dataclass
class PreprocessedText:
    """Normalized text plus lightweight metadata used by later scoring steps."""

    original: str
    cleaned: str
    detected_lang: Optional[str]
    pivot_en: str
    translation_used: bool
    hashtags: List[str]
    mentions: List[str]
    url_domains: List[str]
    url_categories: List[str]
    url_count: int
    emoji_count: int


def _extract_urls(text: str) -> List[str]:
    """Extract raw URLs before cleaning removes them from the analysis text."""
    return URL_RE.findall(text or "")


def _url_domains(urls: List[str]) -> List[str]:
    """Normalize URL hostnames for source-category features."""
    domains: List[str] = []
    for u in urls:
        try:
            netloc = urlparse(u).netloc
            if netloc:
                domains.append(netloc.lower())
        except Exception:
            continue
    return domains


def _categorize_domains(domains: List[str]) -> List[str]:
    """Map known domains to coarse categories used by the baseline score."""
    categories = set()
    for d in domains:
        if d in NEWS_DOMAINS:
            categories.add("news")
        elif d in SOCIAL_DOMAINS:
            categories.add("social")
        elif d in BLOG_DOMAINS:
            categories.add("blog")
        else:
            categories.add("other")
    return sorted(categories)


def clean_text(text: str) -> str:
    """Remove noisy social-media artifacts while preserving configurable tokens."""
    t = text.strip()
    t = URL_RE.sub(" ", t)
    if os.getenv("KEEP_HASHTAGS", "0") != "1":
        t = HASHTAG_RE.sub(" ", t)
    if os.getenv("KEEP_MENTIONS", "0") != "1":
        t = MENTION_RE.sub(" ", t)
    if os.getenv("KEEP_EMOJIS", "0") != "1":
        t = EMOJI_RE.sub(" ", t)
    t = WS_RE.sub(" ", t).strip()
    return t


def detect_lang(text: str) -> Optional[str]:
    """Best-effort language detection; returns None when langdetect is unsure."""
    try:
        return detect(text)
    except LangDetectException:
        return None


@lru_cache(maxsize=4)
def _load_marian_model(model_name: str):
    """Load MarianMT lazily because most local runs keep translation disabled."""
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    return tokenizer, model


def _translate_marian(text: str, lang: str) -> Optional[str]:
    """Translate from the detected language to English using Helsinki MarianMT."""
    model_name = f"Helsinki-NLP/opus-mt-{lang}-en"
    tokenizer, model = _load_marian_model(model_name)
    batch = tokenizer([text], return_tensors="pt", truncation=True)
    generated = model.generate(**batch, max_length=256)
    return tokenizer.batch_decode(generated, skip_special_tokens=True)[0]


@lru_cache(maxsize=1024)
def _translate_cached(mode: str, lang: str, text: str) -> Optional[str]:
    """Cache translations so repeated Streamlit reruns do not repeat work."""
    if mode in {"on", "google"}:
        return GoogleTranslator(source="auto", target="en").translate(text)
    if mode == "marian":
        return _translate_marian(text, lang)
    return None


def to_english(text: str, lang: Optional[str]) -> tuple[str, bool]:
    """Return the English pivot text used by retrieval and scoring.

    Supported modes:
      - TRANSLATION_MODE=off: no translation; pivot text equals cleaned text.
      - TRANSLATION_MODE=on/google: GoogleTranslator via deep-translator.
      - TRANSLATION_MODE=marian: open-source MarianMT model.
    """
    if not text:
        return "", False

    mode = os.getenv("TRANSLATION_MODE", "off").lower()
    if mode == "off":
        return text, False

    if lang == "en":
        return text, False

    if not lang:
        return text, False

    try:
        translated = _translate_cached(mode, lang, text)
        if translated:
            return translated, True
    except Exception:
        return text, False

    return text, False


def preprocess(text: str) -> PreprocessedText:
    """Run the full preprocessing step for one input text."""
    urls = _extract_urls(text)
    hashtags = HASHTAG_RE.findall(text or "")
    mentions = MENTION_RE.findall(text or "")
    emoji_count = len(EMOJI_RE.findall(text or ""))
    domains = _url_domains(urls)
    categories = _categorize_domains(domains)

    cleaned = clean_text(text)
    lang = detect_lang(cleaned) if cleaned else None
    pivot, used = to_english(cleaned, lang)
    return PreprocessedText(
        original=text,
        cleaned=cleaned,
        detected_lang=lang,
        pivot_en=pivot,
        translation_used=used,
        hashtags=hashtags,
        mentions=mentions,
        url_domains=domains,
        url_categories=categories,
        url_count=len(urls),
        emoji_count=emoji_count,
    )
