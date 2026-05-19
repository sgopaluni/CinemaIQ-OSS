"""Unit tests for the in-memory BM25 index."""

from __future__ import annotations

import pytest

from cinemaiq.core import MovieChunk
from cinemaiq.retrieval.core.bm25_index import BM25Index, tokenize


@pytest.mark.unit
def test_tokenize_lowercases_and_strips_punctuation() -> None:
    assert tokenize("Inception (2010): a thief's tale.") == [
        "inception",
        "2010",
        "a",
        "thief's",
        "tale",
    ]


@pytest.mark.unit
def test_empty_index_returns_no_hits() -> None:
    idx = BM25Index.from_chunks([])
    assert idx.search("anything") == []


@pytest.mark.unit
def test_bm25_ranks_relevant_chunk_first() -> None:
    chunks = [
        MovieChunk(
            chunk_id="a", movie_id="m1", text="Inception is a Christopher Nolan film about dreams"
        ),
        MovieChunk(chunk_id="b", movie_id="m2", text="The Matrix is a 1999 science fiction film"),
        MovieChunk(
            chunk_id="c", movie_id="m3", text="Pulp Fiction is a Quentin Tarantino crime film"
        ),
    ]
    idx = BM25Index.from_chunks(chunks)
    hits = idx.search("Christopher Nolan dreams", top_k=3)
    assert hits, "expected at least one hit"
    assert hits[0].chunk.chunk_id == "a"
    assert hits[0].rank == 1
    # Other chunks shouldn't score much for this query.
    if len(hits) > 1:
        assert hits[0].score > hits[1].score


@pytest.mark.unit
def test_bm25_respects_top_k() -> None:
    chunks = [
        MovieChunk(chunk_id=f"c{i}", movie_id=f"m{i}", text=f"common term {i} about movies")
        for i in range(10)
    ]
    idx = BM25Index.from_chunks(chunks)
    assert len(idx.search("movies", top_k=3)) <= 3


@pytest.mark.unit
def test_bm25_no_match_returns_empty() -> None:
    chunks = [MovieChunk(chunk_id="a", movie_id="m1", text="completely different content")]
    idx = BM25Index.from_chunks(chunks)
    assert idx.search("xyzzy quux") == []
