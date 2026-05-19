"""Qdrant indexer.

Idempotent: creates the collection if missing, upserts chunks by deterministic
point id. The point id is a UUID5 derived from ``chunk_id`` so re-runs replace
rather than duplicate.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

from cinemaiq.core import Movie, MovieChunk, get_logger

if TYPE_CHECKING:  # pragma: no cover
    from cinemaiq.data.pipelines.embedder import Embedder

logger = get_logger(__name__)

_NAMESPACE = uuid.UUID("4f2b0d62-1d2e-4e76-9d6b-7a5e2c9c40f1")  # arbitrary, stable


class QdrantIndexer:
    """Upsert ``MovieChunk`` records into a Qdrant collection.

    Args:
        url: Qdrant HTTP endpoint (e.g. ``http://localhost:6333``).
        collection: Target collection name.
        embedder: Embedder backend (any object implementing ``Embedder``).
        api_key: Optional Qdrant Cloud API key.
        recreate: Drop and recreate the collection at start (use sparingly).
    """

    def __init__(
        self,
        *,
        url: str,
        collection: str,
        embedder: Embedder,
        api_key: str | None = None,
        recreate: bool = False,
    ) -> None:
        # Lazy import: qdrant_client pulls in protobufs we don't want at module load.
        from qdrant_client import QdrantClient
        from qdrant_client.http import models as qm

        self._qm = qm
        self.client = QdrantClient(url=url, api_key=api_key)
        self.collection = collection
        self.embedder = embedder
        self._ensure_collection(recreate=recreate)

    def _ensure_collection(self, *, recreate: bool) -> None:
        existing = {c.name for c in self.client.get_collections().collections}
        if self.collection in existing and recreate:
            logger.info("qdrant.recreate_collection", collection=self.collection)
            self.client.delete_collection(self.collection)
            existing.discard(self.collection)

        if self.collection not in existing:
            logger.info(
                "qdrant.create_collection",
                collection=self.collection,
                dim=self.embedder.dim,
            )
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=self._qm.VectorParams(
                    size=self.embedder.dim,
                    distance=self._qm.Distance.COSINE,
                ),
            )

    def upsert(
        self,
        chunks: list[MovieChunk],
        *,
        movie_index: dict[str, Movie] | None = None,
    ) -> int:
        """Embed and upsert chunks. Returns the count written.

        Args:
            chunks: MovieChunk records to index.
            movie_index: Optional ``{movie_id: Movie}`` lookup; when present,
                movie-level metadata (year, genres, directors, language, rating)
                is stored on each chunk's payload so the retrieval service can
                push filters into Qdrant.
        """
        if not chunks:
            return 0
        vectors = self.embedder.embed_batch([c.text for c in chunks])
        points = [
            self._qm.PointStruct(
                id=str(uuid.uuid5(_NAMESPACE, c.chunk_id)),
                vector=vec,
                payload=_build_payload(c, movie_index),
            )
            for c, vec in zip(chunks, vectors, strict=True)
        ]
        self.client.upsert(collection_name=self.collection, points=points)
        return len(points)


def _build_payload(
    chunk: MovieChunk,
    movie_index: dict[str, Movie] | None,
) -> dict[str, object]:
    payload: dict[str, object] = {
        "chunk_id": chunk.chunk_id,
        "movie_id": chunk.movie_id,
        "section": chunk.section,
        "text": chunk.text,
        "token_count": chunk.token_count,
    }
    if movie_index is None:
        return payload
    movie = movie_index.get(chunk.movie_id)
    if movie is None:
        return payload
    payload["title"] = movie.title
    if movie.year is not None:
        payload["year"] = movie.year
    if movie.genres:
        payload["genres"] = list(movie.genres)
    if movie.directors:
        payload["directors"] = list(movie.directors)
    if movie.language:
        payload["language"] = movie.language
    if movie.rating is not None:
        payload["rating"] = movie.rating
    return payload
