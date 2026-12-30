from __future__ import annotations

from dataclasses import dataclass
from typing import List, Dict
import time

try:
    # Free, no key needed
    from duckduckgo_search import DDGS
except Exception:  # pragma: no cover
    DDGS = None


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str


def web_search(query: str, max_results: int = 5) -> List[SearchResult]:
    """
    Free web search using DuckDuckGo via duckduckgo_search.
    Returns a small set of results for research + citations.

    If the library isn't available (or network blocked), returns an empty list.
    """
    if DDGS is None:
        return []

    results: List[SearchResult] = []
    # Some environments throttle; a small backoff helps.
    with DDGS() as ddgs:
        for r in ddgs.text(query, max_results=max_results):
            results.append(
                SearchResult(
                    title=r.get("title", ""),
                    url=r.get("href", ""),
                    snippet=r.get("body", ""),
                )
            )
            time.sleep(0.1)
    return results


def extract_candidate_keywords(topic: str, results: List[SearchResult]) -> List[str]:
    """
    Very small heuristic keyword extractor: pulls repeated nouns-ish tokens from snippets.
    """
    import re
    from collections import Counter

    text = " ".join([topic] + [r.title + " " + r.snippet for r in results]).lower()
    tokens = re.findall(r"[a-zA-Z][a-zA-Z\-]{2,}", text)
    stop = set([
        "the","and","for","with","that","this","from","into","your","you","are","our","their","they",
        "using","use","how","what","why","when","where","will","can","may","more","best","top",
        "guide","tips","learn","new","today","2024","2025","2026"
    ])
    tokens = [t for t in tokens if t not in stop and not t.isdigit()]
    counts = Counter(tokens)
    # Prefer multi-word phrases by biasing known terms:
    seed = [w for w in re.findall(r"[a-zA-Z][a-zA-Z\-]{2,}", topic.lower()) if w not in stop]
    for s in seed:
        counts[s] += 3
    return [w for w,_ in counts.most_common(12)]
