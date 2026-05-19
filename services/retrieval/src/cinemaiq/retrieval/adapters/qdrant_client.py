"""Async Qdrant wrapper.

Two responsibilities:

1. Dense search with payload filters (year/genre/director-like).
2. Bulk corpus fetch so the in-memory BM25 index has something to score.

We use ``AsyncQdrantClient`` from the official client. Filters are
translated from a simple dict shape (suitable for a JSON API) into Qdrant's
``Filter`` model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from cinemaiq.core import MovieChunk, RetrievalHit, get_logger

logger = get_logger(__name__)


@dataclass
class QdrantHit:
    chunk: MovieChunk
    score: float


class QdrantAdapter:
    """Async wrapper around the Qdrant client used by the retrieval service."""

    def __init__(
        self,
        *,
        url: str,
        collection: str,
        api_key: str | None = None,
    ) -> None:
        from qdrant_client import AsyncQdrantClient

        self.collection = collection
        # check_compatibility=False — Phase 1 docker pins server v1.10 while the
        # client lib advances faster. Compatible for our small payload usage.
        self._client = AsyncQdrantClient(
            url=url,
            api_key=api_key,
            check_compatibility=False,
        )

    async def aclose(self) -> None:
        await self._client.close()

    async def healthcheck(self) -> bool:
        try:
            await self._client.get_collections()
        except Exception as exc:
            logger.debug("qdrant.unreachable", error=str(exc))
            return False
        return True

    async def fetch_all_chunks(self, *, batch_size: int = 256) -> list[MovieChunk]:
        """Scroll the whole collection and rebuild MovieChunk records."""
        chunks: list[MovieChunk] = []
        offset: Any = None
        while True:
            points, offset = await self._client.scroll(
                collection_name=self.collection,
                limit=batch_size,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for p in points:
                payload = p.payload or {}
                chunks.append(
                    MovieChunk(
                        chunk_id=str(payload.get("chunk_id", p.id)),
                        movie_id=str(payload.get("movie_id", "unknown")),
                        text=str(payload.get("text", "")),
                        section=payload.get("section", "metadata"),
                        token_count=payload.get("token_count"),
                    )
                )
            if offset is None:
                break
        return chunks

    async def search_dense(
        self,
        *,
        vector: list[float],
        top_k: int,
        filter_payload: dict[str, Any] | None = None,
    ) -> list[QdrantHit]:

        qfilter = _build_filter(filter_payload) if filter_payload else None
        results = await self._client.query_points(
            collection_name=self.collection,
            query=vector,
            limit=top_k,
            query_filter=qfilter,
            with_payload=True,
        )
        out: list[QdrantHit] = []
        for p in results.points:
            payload = p.payload or {}
            out.append(
                QdrantHit(
                    chunk=MovieChunk(
                        chunk_id=str(payload.get("chunk_id", p.id)),
                        movie_id=str(payload.get("movie_id", "unknown")),
                        text=str(payload.get("text", "")),
                        section=payload.get("section", "metadata"),
                        token_count=payload.get("token_count"),
                    ),
                    score=float(p.score),
                )
            )
        return out


def to_retrieval_hits(hits: list[QdrantHit]) -> list[RetrievalHit]:
    return [RetrievalHit(chunk=h.chunk, score=h.score) for h in hits]


def _build_filter(spec: dict[str, Any]) -> Any:
    """Translate the JSON filter dict into qdrant_client.models.Filter.

    Supported keys (all optional, ANDed together):
        - ``movie_id``: exact match.
        - ``section``: ``"metadata"`` | ``"overview"``.
        - ``movie_ids``: list of acceptable movie ids (OR semantics).
        - ``year_gte`` / ``year_lte``: integer year range.
        - ``genres_any``: list — chunk's movie has at least one of these genres.
        - ``directors_any``: list — chunk's movie has at least one of these directors.
        - ``language``: exact match.
        - ``rating_gte``: minimum movie rating.
    """
    from qdrant_client.http import models as qm

    must: list[Any] = []
    if mid := spec.get("movie_id"):
        must.append(qm.FieldCondition(key="movie_id", match=qm.MatchValue(value=str(mid))))
    if section := spec.get("section"):
        must.append(qm.FieldCondition(key="section", match=qm.MatchValue(value=str(section))))
    if movie_ids := spec.get("movie_ids"):
        must.append(
            qm.FieldCondition(
                key="movie_id",
                match=qm.MatchAny(any=[str(x) for x in movie_ids]),
            )
        )
    year_gte = spec.get("year_gte")
    year_lte = spec.get("year_lte")
    if year_gte is not None or year_lte is not None:
        must.append(
            qm.FieldCondition(
                key="year",
                range=qm.Range(gte=year_gte, lte=year_lte),
            )
        )
    if genres := spec.get("genres_any"):
        must.append(
            qm.FieldCondition(
                key="genres",
                match=qm.MatchAny(any=[str(g) for g in genres]),
            )
        )
    if directors := spec.get("directors_any"):
        must.append(
            qm.FieldCondition(
                key="directors",
                match=qm.MatchAny(any=[str(d) for d in directors]),
            )
        )
    if lang := spec.get("language"):
        must.append(qm.FieldCondition(key="language", match=qm.MatchValue(value=str(lang))))
    if (rating_gte := spec.get("rating_gte")) is not None:
        must.append(qm.FieldCondition(key="rating", range=qm.Range(gte=float(rating_gte))))
    return qm.Filter(must=must) if must else None
