"""Unit tests for the chunker."""

from __future__ import annotations

import pytest

from cinemaiq.core import Movie
from cinemaiq.data.pipelines.chunker import chunk_movie


@pytest.mark.unit
def test_chunker_emits_metadata_only_when_overview_missing() -> None:
    movie = Movie(id="tmdb:1", title="Solo")
    chunks = list(chunk_movie(movie))
    assert len(chunks) == 1
    assert chunks[0].section == "metadata"


@pytest.mark.unit
def test_chunker_emits_metadata_and_overview() -> None:
    movie = Movie(
        id="tmdb:1",
        title="Solo",
        year=2024,
        genres=["Drama"],
        overview="A solitary protagonist confronts the dark.",
    )
    chunks = list(chunk_movie(movie))
    sections = {c.section for c in chunks}
    assert sections == {"metadata", "overview"}
    for c in chunks:
        assert c.movie_id == "tmdb:1"
        assert c.text
        assert c.token_count is not None and c.token_count > 0


@pytest.mark.unit
def test_chunk_ids_are_stable() -> None:
    movie = Movie(id="tmdb:1", title="Solo", overview="x")
    a = list(chunk_movie(movie))
    b = list(chunk_movie(movie))
    assert [c.chunk_id for c in a] == [c.chunk_id for c in b]
