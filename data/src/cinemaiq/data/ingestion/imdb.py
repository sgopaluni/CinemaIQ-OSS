"""IMDb sample loader.

IMDb does not publish a real-time API. For the 7-day build we ship a small
curated JSONL with IMDb-style enrichments (ratings, director/cast) merged
onto a subset of the TMDb sample. This loader is the seam where a future
implementation could plug in the IMDb non-commercial datasets
(https://datasets.imdbws.com/) or a scraped reviews corpus.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from cinemaiq.core import Movie
from cinemaiq.data.ingestion.samples import load_samples


def load_imdb_sample(path: Path | None = None, *, limit: int | None = None) -> Iterator[Movie]:
    """Yield IMDb-enriched movie records.

    Phase 1: reuses the committed JSONL sample, which is itself sourced from
    TMDb but carries IMDb-style rating/cast fields. Phase 2+ will introduce a
    real IMDb merge step.
    """
    for movie in load_samples(path=path, limit=limit):
        # Stamp the source so downstream filters can prefer IMDb-tagged records.
        yield movie.model_copy(update={"source": "imdb"})
