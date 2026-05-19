"""In-memory BM25 index over the chunk corpus.

The retrieval service loads every chunk's text from Qdrant at startup and
builds a `rank_bm25` BM25Okapi over the tokenized passages. For 100 chunks
this is trivial and gives us lexical recall to fuse with dense scores.

Phase 5 may externalize this (OpenSearch, Elasticsearch) if corpus size
grows. The interface below stays the same.
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass

from rank_bm25 import BM25Okapi

from cinemaiq.core import MovieChunk, get_logger

logger = get_logger(__name__)

_TOKEN_RE = re.compile(r"[A-Za-z0-9']+")


def tokenize(text: str) -> list[str]:
    """Lowercase + alphanumeric tokenization used both at index- and query-time."""
    return [t.lower() for t in _TOKEN_RE.findall(text)]


@dataclass(frozen=True)
class BM25Hit:
    chunk: MovieChunk
    score: float
    rank: int  # 1-based


class BM25Index:
    """Thread-safe BM25 over the loaded corpus.

    Build with ``BM25Index.from_chunks``; query with ``search``.
    """

    def __init__(self, chunks: list[MovieChunk]) -> None:
        self._chunks = chunks
        self._tokenized = [tokenize(c.text) for c in chunks]
        self._index = BM25Okapi(self._tokenized) if self._tokenized else None
        self._lock = threading.Lock()

    @classmethod
    def from_chunks(cls, chunks: list[MovieChunk]) -> BM25Index:
        idx = cls(chunks)
        logger.info("bm25.built", n_chunks=len(chunks))
        return idx

    def __len__(self) -> int:
        return len(self._chunks)

    @property
    def chunks(self) -> list[MovieChunk]:
        return self._chunks

    def search(self, query: str, *, top_k: int = 10) -> list[BM25Hit]:
        if self._index is None or not query.strip():
            return []
        tokens = tokenize(query)
        with self._lock:
            scores = self._index.get_scores(tokens)
        ranked = sorted(
            enumerate(scores),
            key=lambda pair: pair[1],
            reverse=True,
        )
        out: list[BM25Hit] = []
        for rank, (idx, score) in enumerate(ranked[:top_k], start=1):
            if score <= 0.0:
                break  # BM25Okapi returns zero/negative for non-matches
            out.append(BM25Hit(chunk=self._chunks[idx], score=float(score), rank=rank))
        return out
