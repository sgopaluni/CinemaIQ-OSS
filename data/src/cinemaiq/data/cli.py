"""Typer CLI for the data package.

Usage:
    python -m cinemaiq.data ingest --source samples --limit 50
    python -m cinemaiq.data ingest --source tmdb --limit 200
    python -m cinemaiq.data ingest --source imdb --limit 50
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterable
from typing import Annotated

import typer

from cinemaiq.core import Movie, configure_logging, get_logger
from cinemaiq.data.config import DataSettings, get_settings
from cinemaiq.data.ingestion import TMDbClient, load_imdb_sample, load_samples
from cinemaiq.data.pipelines import QdrantIndexer, build_embedder, chunk_movie

app = typer.Typer(
    name="cinemaiq-data",
    help="CinemaIQ data ingestion CLI.",
    no_args_is_help=True,
)

logger = get_logger(__name__)


@app.callback()
def _root() -> None:
    """CinemaIQ data CLI.

    Empty callback so Typer treats this as a multi-command app even while
    only ``ingest`` is implemented. Future phases add ``validate``, ``stats``, etc.
    """


SourceOpt = Annotated[
    str,
    typer.Option(
        "--source",
        help="Where to read movies from: 'samples', 'tmdb', or 'imdb'.",
    ),
]
LimitOpt = Annotated[int, typer.Option("--limit", min=1, help="Maximum movies to ingest.")]
RecreateOpt = Annotated[
    bool,
    typer.Option("--recreate/--no-recreate", help="Drop and recreate the Qdrant collection."),
]


@app.command(help="Ingest movies from a source and index them into Qdrant.")
def ingest(
    source: SourceOpt = "samples",
    limit: LimitOpt = 50,
    recreate: RecreateOpt = False,
) -> None:
    settings = get_settings()
    configure_logging(level=settings.log_level, fmt=settings.log_format)
    logger.info("ingest.start", source=source, limit=limit, qdrant=settings.qdrant_url)

    movies = list(_load_movies(source=source, limit=limit, settings=settings))
    if not movies:
        typer.echo("No movies loaded — aborting.")
        raise typer.Exit(code=1)
    logger.info("ingest.loaded", count=len(movies))

    chunks = [chunk for movie in movies for chunk in chunk_movie(movie)]
    logger.info("ingest.chunked", count=len(chunks))

    embedder = build_embedder(
        settings.embedding_backend,
        dim=settings.qdrant_vector_size,
        model_name=settings.embedding_model,
        retrieval_url=settings.retrieval_url,
    )
    indexer = QdrantIndexer(
        url=settings.qdrant_url,
        collection=settings.qdrant_collection,
        embedder=embedder,
        api_key=settings.qdrant_api_key,
        recreate=recreate,
    )
    movie_index = {m.id: m for m in movies}
    written = indexer.upsert(chunks, movie_index=movie_index)
    logger.info(
        "ingest.done",
        collection=settings.qdrant_collection,
        points_written=written,
    )
    typer.echo(
        f"Ingested {len(movies)} movies → {written} chunks → "
        f"collection '{settings.qdrant_collection}' on {settings.qdrant_url}"
    )


def _load_movies(*, source: str, limit: int, settings: DataSettings) -> Iterable[Movie]:
    if source == "samples":
        return list(load_samples(limit=limit))
    if source == "imdb":
        return list(load_imdb_sample(limit=limit))
    if source == "tmdb":
        if not settings.tmdb_api_key:
            raise typer.BadParameter(
                "TMDB_API_KEY is not set. Add it to .env or use --source samples."
            )
        return asyncio.run(
            _load_tmdb(
                api_key=settings.tmdb_api_key,
                limit=limit,
                base_url=settings.tmdb_api_base_url,
                rate=settings.tmdb_rate_limit_per_sec,
            )
        )
    raise typer.BadParameter(f"Unknown source '{source}'. Use samples | tmdb | imdb.")


async def _load_tmdb(*, api_key: str, limit: int, base_url: str, rate: float) -> list[Movie]:
    async with TMDbClient(api_key=api_key, base_url=base_url, rate_limit_per_sec=rate) as client:
        return [m async for m in client.discover_popular(limit=limit)]


if __name__ == "__main__":
    app()
