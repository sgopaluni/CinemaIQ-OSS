"""Verify the committed samples JSONL parses into Movie records."""

from __future__ import annotations

import pytest

from cinemaiq.data.ingestion.samples import load_samples


@pytest.mark.unit
def test_samples_load() -> None:
    movies = list(load_samples())
    assert len(movies) >= 50, f"expected >= 50 sample movies, got {len(movies)}"


@pytest.mark.unit
def test_samples_have_required_fields() -> None:
    movies = list(load_samples(limit=5))
    for m in movies:
        assert m.id.startswith(("tmdb:", "imdb:"))
        assert m.title
        assert m.year is None or 1900 <= m.year <= 2100


@pytest.mark.unit
def test_samples_respects_limit() -> None:
    assert len(list(load_samples(limit=10))) == 10
