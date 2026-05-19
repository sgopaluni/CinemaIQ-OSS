"""Movie → MovieChunk segmentation.

Phase 1 keeps chunking simple: each movie contributes at most two chunks —
one for structured metadata (title, year, directors, cast, genres) and one
for the overview/synopsis. Phase 2 introduces token-budgeted sliding-window
chunks once reviews are joined in.
"""

from __future__ import annotations

from collections.abc import Iterable

from cinemaiq.core import Movie, MovieChunk

_METADATA_TEMPLATE = (
    "{title} ({year}). Directed by {directors}. "
    "Cast: {cast}. Genres: {genres}. Language: {language}. "
    "Rating: {rating} ({vote_count} votes)."
)


def chunk_movie(movie: Movie) -> Iterable[MovieChunk]:
    """Yield the chunks produced from a single movie record."""
    yield _metadata_chunk(movie)
    if movie.overview:
        yield _overview_chunk(movie)


def _metadata_chunk(movie: Movie) -> MovieChunk:
    text = _METADATA_TEMPLATE.format(
        title=movie.title,
        year=movie.year if movie.year is not None else "year unknown",
        directors=", ".join(movie.directors) if movie.directors else "unknown",
        cast=", ".join(movie.cast) if movie.cast else "unknown",
        genres=", ".join(movie.genres) if movie.genres else "uncategorized",
        language=movie.language or "unknown",
        rating=f"{movie.rating:.1f}" if movie.rating is not None else "n/a",
        vote_count=movie.vote_count if movie.vote_count is not None else "n/a",
    )
    return MovieChunk(
        chunk_id=f"{movie.id}::metadata",
        movie_id=movie.id,
        text=text,
        section="metadata",
        token_count=_approx_tokens(text),
    )


def _overview_chunk(movie: Movie) -> MovieChunk:
    assert movie.overview is not None
    return MovieChunk(
        chunk_id=f"{movie.id}::overview",
        movie_id=movie.id,
        text=movie.overview,
        section="overview",
        token_count=_approx_tokens(movie.overview),
    )


def _approx_tokens(text: str) -> int:
    """Crude token estimate: ~1 token per 4 chars. Good enough for budgeting."""
    return max(1, len(text) // 4)
