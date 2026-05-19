"""Pydantic v2 models that cross service boundaries.

Keep this module dependency-free beyond pydantic. Services import these types
to talk to each other over HTTP and to serialize state in LangGraph.
"""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Source = Literal["tmdb", "imdb", "reviews", "samples"]


class Movie(BaseModel):
    """Canonical movie metadata, the unit of ingestion."""

    model_config = ConfigDict(frozen=True)

    id: str = Field(description="Stable id, prefer 'tmdb:<id>' or 'imdb:<id>'.")
    title: str
    original_title: str | None = None
    release_date: date | None = None
    year: int | None = None
    runtime_minutes: int | None = None
    genres: list[str] = Field(default_factory=list)
    directors: list[str] = Field(default_factory=list)
    cast: list[str] = Field(default_factory=list)
    tagline: str | None = None
    overview: str | None = None
    rating: float | None = Field(default=None, ge=0, le=10)
    vote_count: int | None = Field(default=None, ge=0)
    language: str | None = None
    source: Source = "samples"


class MovieChunk(BaseModel):
    """A chunked passage from a movie record, ready for embedding and indexing."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str
    movie_id: str
    text: str
    section: Literal["overview", "review", "metadata", "synopsis"] = "overview"
    token_count: int | None = None


class RetrievalHit(BaseModel):
    """A single hit returned by the retrieval service."""

    chunk: MovieChunk
    score: float
    rerank_score: float | None = None


class Citation(BaseModel):
    """A citation attached to an agent's final answer."""

    movie_id: str
    title: str
    chunk_id: str | None = None
    url: str | None = None
