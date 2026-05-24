"""Optional linguistic diagnostics for qualitative analysis.

These features are descriptive, not decisive: sentiment, simple emotion counts,
entities, and topic keywords can help explain cases in the thesis discussion
without being required for the core reliability score.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple
import re

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF


@dataclass
class SentimentResult:
    """VADER sentiment label and compound score."""

    label: str
    score: float


EMOTION_LEXICON = {
    "anger": {"angry", "rage", "furious", "hate", "outrage"},
    "fear": {"fear", "afraid", "terror", "panic", "risk"},
    "sadness": {"sad", "grief", "cry", "loss", "depressed"},
    "joy": {"joy", "happy", "delight", "smile", "love"},
    "surprise": {"surprise", "shocked", "unexpected", "sudden"},
    "disgust": {"disgust", "gross", "nasty", "repulsed"},
    "trust": {"trust", "credible", "reliable", "verified"},
    "anticipation": {"anticipate", "expect", "forecast", "predict"},
}

WORD_RE = re.compile(r"[A-Za-z']+")


def _sentiment_label(compound: float) -> str:
    """Map VADER's compound score to positive/negative/neutral labels."""
    if compound >= 0.05:
        return "pos"
    if compound <= -0.05:
        return "neg"
    return "neu"


def _load_spacy():
    """Load spaCy's small English model if it is installed locally."""
    try:
        import spacy

        return spacy.load("en_core_web_sm")
    except Exception:
        return None


def _extract_entities(texts: List[str]) -> List[List[Dict[str, str]]]:
    """Extract named entities when spaCy is available; otherwise return blanks."""
    nlp = _load_spacy()
    if nlp is None:
        return [[] for _ in texts]

    out: List[List[Dict[str, str]]] = []
    for doc in nlp.pipe(texts):
        ents = [{"text": ent.text, "label": ent.label_} for ent in doc.ents]
        out.append(ents)
    return out


def _emotion_profile(text: str) -> Tuple[Dict[str, int], Optional[str]]:
    """Count simple lexicon matches for coarse emotion categories."""
    tokens = [t.lower() for t in WORD_RE.findall(text or "")]
    counts: Dict[str, int] = {k: 0 for k in EMOTION_LEXICON}
    for tok in tokens:
        for emotion, vocab in EMOTION_LEXICON.items():
            if tok in vocab:
                counts[emotion] += 1
    top_emotion = None
    if any(counts.values()):
        top_emotion = max(counts.items(), key=lambda x: x[1])[0]
    return counts, top_emotion


def _topic_model(texts: List[str], n_topics: int) -> tuple[List[Optional[str]], List[str]]:
    """Build small NMF topic labels for batches with at least two texts."""
    if len(texts) < 2:
        return [None for _ in texts], []

    vectorizer = TfidfVectorizer(stop_words="english", max_features=1000)
    X = vectorizer.fit_transform(texts)
    if X.shape[1] < 2:
        return [None for _ in texts], []

    n = max(1, min(n_topics, X.shape[0], 5))
    nmf = NMF(n_components=n, random_state=0, init="nndsvd", max_iter=200)
    W = nmf.fit_transform(X)
    H = nmf.components_
    terms = vectorizer.get_feature_names_out()

    topic_keywords: List[str] = []
    for t in range(n):
        top_idx = H[t].argsort()[-5:][::-1]
        keywords = ", ".join(terms[i] for i in top_idx)
        topic_keywords.append(keywords)

    topic_assign = W.argmax(axis=1)
    topic_labels = [topic_keywords[int(i)] if topic_keywords else None for i in topic_assign]
    return topic_labels, topic_keywords


def analyze_texts(texts: List[str], n_topics: int = 3) -> Dict[str, object]:
    """Run optional linguistic diagnostics over a list of pivot texts."""
    analyzer = SentimentIntensityAnalyzer()
    sentiments: List[SentimentResult] = []
    for t in texts:
        score = analyzer.polarity_scores(t or "")
        sentiments.append(SentimentResult(label=_sentiment_label(score["compound"]), score=score["compound"]))

    emotions: List[Dict[str, int]] = []
    top_emotions: List[Optional[str]] = []
    for t in texts:
        counts, top = _emotion_profile(t)
        emotions.append(counts)
        top_emotions.append(top)

    entities = _extract_entities(texts)
    topic_labels, topic_keywords = _topic_model(texts, n_topics=n_topics)

    return {
        "sentiments": sentiments,
        "emotions": emotions,
        "top_emotions": top_emotions,
        "entities": entities,
        "topic_labels": topic_labels,
        "topic_keywords": topic_keywords,
    }
