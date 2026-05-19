"""Hybrid fusion of BM25 (lexical) and Qdrant (dense) ranked lists.

We use Reciprocal Rank Fusion (RRF). It's parameter-light, score-agnostic
(so we don't have to normalize BM25's unbounded scores against cosine), and
empirically strong on movie-domain hybrid retrieval.

    RRF(d) = sum over each ranker r of   1 / (k + rank_r(d))

``k=60`` is the value from the original RRF paper (Cormack et al. 2009);
we expose it as a parameter for tuning in Phase 5.
"""

from __future__ import annotations

from dataclasses import dataclass

from cinemaiq.core import MovieChunk


@dataclass(frozen=True)
class FusedHit:
    chunk: MovieChunk
    rrf_score: float
    bm25_rank: int | None
    dense_rank: int | None


def reciprocal_rank_fusion(
    *,
    bm25: list[tuple[MovieChunk, int]],
    dense: list[tuple[MovieChunk, int]],
    k: int = 60,
    top_k: int = 10,
) -> list[FusedHit]:
    """Fuse two ranked lists by RRF.

    Args:
        bm25: ``[(chunk, rank), ...]`` sorted by BM25 rank ascending (rank 1 = best).
        dense: ``[(chunk, rank), ...]`` sorted by dense rank ascending.
        k: RRF dampening constant.
        top_k: Number of fused hits to return.
    """
    rrf: dict[str, float] = {}
    by_id: dict[str, MovieChunk] = {}
    bm25_ranks: dict[str, int] = {}
    dense_ranks: dict[str, int] = {}

    for chunk, rank in bm25:
        rrf[chunk.chunk_id] = rrf.get(chunk.chunk_id, 0.0) + 1.0 / (k + rank)
        by_id[chunk.chunk_id] = chunk
        bm25_ranks[chunk.chunk_id] = rank

    for chunk, rank in dense:
        rrf[chunk.chunk_id] = rrf.get(chunk.chunk_id, 0.0) + 1.0 / (k + rank)
        by_id.setdefault(chunk.chunk_id, chunk)
        dense_ranks[chunk.chunk_id] = rank

    fused = [
        FusedHit(
            chunk=by_id[cid],
            rrf_score=score,
            bm25_rank=bm25_ranks.get(cid),
            dense_rank=dense_ranks.get(cid),
        )
        for cid, score in rrf.items()
    ]
    fused.sort(key=lambda h: h.rrf_score, reverse=True)
    return fused[:top_k]
