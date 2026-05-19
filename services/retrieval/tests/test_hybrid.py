"""Unit tests for Reciprocal Rank Fusion."""

from __future__ import annotations

import pytest

from cinemaiq.core import MovieChunk
from cinemaiq.retrieval.core.hybrid import reciprocal_rank_fusion


def _chunk(cid: str) -> MovieChunk:
    return MovieChunk(chunk_id=cid, movie_id=f"m_{cid}", text=cid)


@pytest.mark.unit
def test_rrf_promotes_doc_present_in_both_lists() -> None:
    a, b, c = _chunk("a"), _chunk("b"), _chunk("c")
    fused = reciprocal_rank_fusion(
        bm25=[(a, 1), (b, 2), (c, 3)],
        dense=[(c, 1), (a, 2), (b, 3)],
        k=60,
        top_k=3,
    )
    # 'a' appears at ranks 1 and 2; should score higher than b or c which each appear at 2,3 / 1,3.
    ids = [h.chunk.chunk_id for h in fused]
    assert ids[0] == "a"


@pytest.mark.unit
def test_rrf_handles_disjoint_lists() -> None:
    a, b = _chunk("a"), _chunk("b")
    fused = reciprocal_rank_fusion(
        bm25=[(a, 1)],
        dense=[(b, 1)],
        k=60,
        top_k=2,
    )
    assert {h.chunk.chunk_id for h in fused} == {"a", "b"}
    # Tie at rank 1 from each → scores equal.
    assert fused[0].rrf_score == fused[1].rrf_score


@pytest.mark.unit
def test_rrf_top_k_caps_results() -> None:
    chunks = [_chunk(str(i)) for i in range(20)]
    bm25 = [(c, i + 1) for i, c in enumerate(chunks)]
    dense = [(c, 20 - i) for i, c in enumerate(chunks)]
    assert len(reciprocal_rank_fusion(bm25=bm25, dense=dense, top_k=5)) == 5


@pytest.mark.unit
def test_rrf_score_decreases_with_rank() -> None:
    a, b = _chunk("a"), _chunk("b")
    fused = reciprocal_rank_fusion(
        bm25=[(a, 1), (b, 100)],
        dense=[(a, 1), (b, 100)],
        k=60,
        top_k=2,
    )
    assert fused[0].chunk.chunk_id == "a"
    assert fused[0].rrf_score > fused[1].rrf_score


@pytest.mark.unit
def test_rrf_carries_rank_metadata() -> None:
    a = _chunk("a")
    fused = reciprocal_rank_fusion(bm25=[(a, 3)], dense=[(a, 7)], top_k=1)
    assert fused[0].bm25_rank == 3
    assert fused[0].dense_rank == 7
