from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

try:
    import faiss  # type: ignore
except Exception:  # pragma: no cover
    faiss = None


@dataclass
class Chunk:
    id: str
    text: str
    metadata: Dict[str, Any]


def _tokenize(text: str) -> List[str]:
    return [t for t in "".join([c.lower() if c.isalnum() else " " for c in text]).split() if t]


class HybridIndex:
    """Hybrid (semantic + keyword) retrieval over chunks.

    - Semantic: sentence-transformers + FAISS (cosine via normalized vectors)
    - Keyword: BM25 over tokenized text
    """

    def __init__(self, embed_model: str = "all-MiniLM-L6-v2"):
        self.embedder = SentenceTransformer(embed_model)
        self.chunks: List[Chunk] = []
        self._bm25: Optional[BM25Okapi] = None
        self._bm25_corpus: List[List[str]] = []
        self._faiss = None
        self._dim: Optional[int] = None
        self._vecs: Optional[np.ndarray] = None

    def add(self, chunks: Sequence[Chunk]) -> None:
        self.chunks.extend(list(chunks))

    def build(self) -> None:
        # Keyword index
        self._bm25_corpus = [_tokenize(c.text) for c in self.chunks]
        self._bm25 = BM25Okapi(self._bm25_corpus) if self._bm25_corpus else None

        # Semantic index
        if not self.chunks:
            self._faiss = None
            self._vecs = None
            return

        vecs = self.embedder.encode([c.text for c in self.chunks], normalize_embeddings=True)
        vecs = np.asarray(vecs, dtype="float32")
        self._vecs = vecs
        self._dim = vecs.shape[1]

        if faiss is None:
            # We'll still allow brute-force fallback
            self._faiss = None
            return

        index = faiss.IndexFlatIP(self._dim)
        index.add(vecs)
        self._faiss = index

    def search(self, query: str, k: int = 6, alpha: float = 0.6) -> List[Tuple[Chunk, float]]:
        """Return top-k chunks with a combined score.
        alpha: weight on semantic (0..1).
        """
        if not self.chunks:
            return []

        # Semantic scores
        sem_scores = np.zeros(len(self.chunks), dtype="float32")
        qv = self.embedder.encode([query], normalize_embeddings=True).astype("float32")[0]
        if self._faiss is not None:
            D, I = self._faiss.search(np.expand_dims(qv, 0), min(k * 10, len(self.chunks)))
            for score, idx in zip(D[0].tolist(), I[0].tolist()):
                if idx >= 0:
                    sem_scores[idx] = max(sem_scores[idx], float(score))
        else:
            # brute force dot product with normalized vectors
            if self._vecs is not None:
                sem_scores = (self._vecs @ qv).astype("float32")

        # Keyword scores (BM25)
        kw_scores = np.zeros(len(self.chunks), dtype="float32")
        if self._bm25 is not None:
            scores = self._bm25.get_scores(_tokenize(query))
            kw_scores = np.asarray(scores, dtype="float32")

        # Normalize
        def _norm(x: np.ndarray) -> np.ndarray:
            mn, mx = float(x.min()), float(x.max())
            if mx - mn < 1e-6:
                return np.zeros_like(x)
            return (x - mn) / (mx - mn)

        sem_n = _norm(sem_scores)
        kw_n = _norm(kw_scores)
        combined = alpha * sem_n + (1 - alpha) * kw_n

        top_idx = combined.argsort()[::-1][:k]
        return [(self.chunks[i], float(combined[i])) for i in top_idx]

    def filter_chunks(self, source_type: Optional[str] = None) -> List[Chunk]:
        if source_type is None:
            return list(self.chunks)
        return [c for c in self.chunks if c.metadata.get("source_type") == source_type]
