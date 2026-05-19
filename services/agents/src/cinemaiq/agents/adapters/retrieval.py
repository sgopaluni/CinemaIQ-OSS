"""Async HTTP client wrapping the retrieval service /search endpoint."""

from __future__ import annotations

from typing import Any

import httpx

from cinemaiq.core import RetrievalHit, get_logger

logger = get_logger(__name__)


class RetrievalAdapter:
    """Thin async wrapper around the retrieval service.

    Instantiated once at startup (lifespan) and stored on app.state so every
    request reuses the same connection pool.
    """

    def __init__(self, base_url: str, *, timeout: float = 30.0) -> None:
        self._base = base_url.rstrip("/")
        self._client = httpx.AsyncClient(base_url=self._base, timeout=timeout)

    async def aclose(self) -> None:
        await self._client.aclose()

    async def search(
        self,
        query: str,
        *,
        top_k: int = 10,
        candidates_k: int = 30,
        filters: dict[str, Any] | None = None,
        rerank: bool = True,
        rewrite_query: bool = True,
    ) -> list[RetrievalHit]:
        payload: dict[str, Any] = {
            "query": query,
            "top_k": top_k,
            "candidates_k": candidates_k,
            "rerank": rerank,
            "rewrite_query": rewrite_query,
        }
        if filters:
            payload["filters"] = filters

        try:
            resp = await self._client.post("/search", json=payload)
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            logger.warning("retrieval.search.error", error=str(exc))
            return []

        body = resp.json()
        hits = [RetrievalHit.model_validate(h) for h in body.get("hits", [])]
        logger.debug(
            "retrieval.search.ok",
            query=query[:80],
            hits=len(hits),
            rewritten=body.get("rewritten_query", query)[:80],
        )
        return hits
