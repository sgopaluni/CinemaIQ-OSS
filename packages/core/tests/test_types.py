"""Smoke tests for the shared types — verifies Pydantic v2 models construct cleanly."""

from __future__ import annotations

import pytest

from cinemaiq.core import Citation, Movie, MovieChunk, RetrievalHit


@pytest.mark.unit
def test_movie_minimal_construction() -> None:
    m = Movie(id="tmdb:27205", title="Inception")
    assert m.id == "tmdb:27205"
    assert m.genres == []
    assert m.source == "samples"


@pytest.mark.unit
def test_retrieval_hit_carries_chunk() -> None:
    chunk = MovieChunk(chunk_id="c1", movie_id="tmdb:27205", text="dreams within dreams")
    hit = RetrievalHit(chunk=chunk, score=0.91, rerank_score=0.88)
    assert hit.chunk.movie_id == "tmdb:27205"
    assert hit.rerank_score == 0.88


@pytest.mark.unit
def test_citation_optional_fields() -> None:
    c = Citation(movie_id="tmdb:27205", title="Inception")
    assert c.url is None
