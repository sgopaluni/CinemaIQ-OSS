"""Retrieval pipeline: rewrite → embed → BM25 + dense → fuse → rerank.

The pipeline is the unit the /search route delegates to. It's deliberately
explicit (no hidden state) so swapping any stage out in Phase 5 is local.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from cinemaiq.core import RetrievalHit, get_logger
from cinemaiq.retrieval.adapters import BGEReranker, QdrantAdapter, SentenceTransformersEmbedder
from cinemaiq.retrieval.core.bm25_index import BM25Index
from cinemaiq.retrieval.core.hybrid import reciprocal_rank_fusion
from cinemaiq.retrieval.core.query_rewriter import QueryRewriter

logger = get_logger(__name__)


@dataclass(frozen=True)
class SearchRequest:
    query: str
    top_k: int = 10
    candidates_k: int = 30  # how many to fetch from each retriever before fusion
    filters: dict[str, Any] = field(default_factory=dict)
    rerank: bool = True
    rewrite_query: bool = True


@dataclass(frozen=True)
class SearchResult:
    hits: list[RetrievalHit]
    rewritten_query: str
    diagnostics: dict[str, Any]


class SearchPipeline:
    """Composes rewriter + embedder + retrievers + reranker into one call."""

    def __init__(
        self,
        *,
        rewriter: QueryRewriter,
        embedder: SentenceTransformersEmbedder,
        bm25: BM25Index,
        qdrant: QdrantAdapter,
        reranker: BGEReranker,
        rrf_k: int = 60,
    ) -> None:
        self._rewriter = rewriter
        self._embedder = embedder
        self._bm25 = bm25
        self._qdrant = qdrant
        self._reranker = reranker
        self._rrf_k = rrf_k

    async def search(self, req: SearchRequest) -> SearchResult:
        diagnostics: dict[str, Any] = {}
        t0 = time.perf_counter()

        rewritten = (
            await self._rewriter.rewrite(req.query) if req.rewrite_query else req.query.strip()
        )
        diagnostics["rewrite_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        # BM25 (lexical) — synchronous, in-memory, cheap.
        t1 = time.perf_counter()
        bm25_hits = self._bm25.search(rewritten, top_k=req.candidates_k)
        diagnostics["bm25_ms"] = round((time.perf_counter() - t1) * 1000, 2)
        diagnostics["bm25_n"] = len(bm25_hits)

        # Dense via Qdrant.
        t2 = time.perf_counter()
        vector = self._embedder.embed_query(rewritten)
        diagnostics["embed_query_ms"] = round((time.perf_counter() - t2) * 1000, 2)

        t3 = time.perf_counter()
        dense_hits = await self._qdrant.search_dense(
            vector=vector,
            top_k=req.candidates_k,
            filter_payload=req.filters or None,
        )
        diagnostics["dense_ms"] = round((time.perf_counter() - t3) * 1000, 2)
        diagnostics["dense_n"] = len(dense_hits)

        # Apply payload-level filters to the BM25 set after the fact
        # (BM25 is in-memory and not aware of Qdrant payload filters).
        if req.filters:
            allowed_movie_ids = {h.chunk.movie_id for h in dense_hits}
            # If a filter narrowed dense down to a small set, restrict BM25 to that set.
            if allowed_movie_ids:
                bm25_hits = [h for h in bm25_hits if h.chunk.movie_id in allowed_movie_ids]

        fused = reciprocal_rank_fusion(
            bm25=[(h.chunk, h.rank) for h in bm25_hits],
            dense=[(h.chunk, i + 1) for i, h in enumerate(dense_hits)],
            k=self._rrf_k,
            top_k=req.candidates_k,
        )
        diagnostics["fused_n"] = len(fused)

        if not fused:
            diagnostics["total_ms"] = round((time.perf_counter() - t0) * 1000, 2)
            return SearchResult(hits=[], rewritten_query=rewritten, diagnostics=diagnostics)

        if req.rerank:
            t4 = time.perf_counter()
            rerank_input = [f.chunk.text for f in fused]
            reranked = self._reranker.rerank(rewritten, rerank_input, top_k=req.top_k)
            diagnostics["rerank_ms"] = round((time.perf_counter() - t4) * 1000, 2)
            hits = [
                RetrievalHit(
                    chunk=fused[r.index].chunk,
                    score=fused[r.index].rrf_score,
                    rerank_score=r.score,
                )
                for r in reranked
            ]
        else:
            hits = [
                RetrievalHit(chunk=f.chunk, score=f.rrf_score, rerank_score=None)
                for f in fused[: req.top_k]
            ]

        diagnostics["total_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        logger.info("search.done", **{k: diagnostics.get(k) for k in ("total_ms", "fused_n")})
        return SearchResult(hits=hits, rewritten_query=rewritten, diagnostics=diagnostics)
