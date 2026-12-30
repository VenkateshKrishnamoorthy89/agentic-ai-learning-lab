from __future__ import annotations

from dataclasses import dataclass
from typing import List, Dict
import re


@dataclass
class EvalResult:
    relevance_score: float
    quality_score: float
    notes: List[str]


def evaluate_content(content: str, *, keywords: List[str]) -> EvalResult:
    """
    Lightweight heuristic evaluation:
    - relevance: keyword coverage
    - quality: min length + structure signals
    """
    notes: List[str] = []

    content_l = content.lower()
    hits = sum(1 for k in keywords if k.lower() in content_l)
    coverage = hits / max(1, len(keywords))

    # Quality heuristics
    length = len(content.split())
    has_title = bool(re.search(r"^#\s+.+", content, flags=re.M))
    has_meta = "meta description" in content_l or "meta-description" in content_l

    quality = 0.0
    quality += 0.4 if length >= 350 else (0.2 if length >= 180 else 0.05)
    quality += 0.3 if has_title else 0.0
    quality += 0.3 if has_meta else 0.0

    if coverage < 0.35:
        notes.append(f"Low keyword coverage ({coverage:.0%}).")
    if length < 180:
        notes.append("Content is short; consider expanding.")
    if not has_title:
        notes.append("Missing a clear title heading (# Title).")
    if not has_meta:
        notes.append("Missing meta description.")

    return EvalResult(relevance_score=coverage, quality_score=min(1.0, quality), notes=notes)
