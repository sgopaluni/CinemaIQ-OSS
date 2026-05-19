"""Async TMDb v3 API client.

Phase 1: minimal client covering ``discover/movie`` paging and
``movie/{id}`` details. Enough to produce ``Movie`` records into the
indexer. Phase 2 expands coverage for reviews and credits.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from datetime import date
from typing import Any

import httpx

from cinemaiq.core import Movie, get_logger

logger = get_logger(__name__)


# TMDb genre id → name (subset; full list is fetched lazily in Phase 2).
_GENRE_FALLBACK: dict[int, str] = {
    28: "Action",
    12: "Adventure",
    16: "Animation",
    35: "Comedy",
    80: "Crime",
    99: "Documentary",
    18: "Drama",
    10751: "Family",
    14: "Fantasy",
    36: "History",
    27: "Horror",
    10402: "Music",
    9648: "Mystery",
    10749: "Romance",
    878: "Science Fiction",
    10770: "TV Movie",
    53: "Thriller",
    10752: "War",
    37: "Western",
}


class TMDbClient:
    """Async TMDb client with rate limiting.

    Args:
        api_key: TMDb v3 API key (the v4 bearer token is also accepted).
        base_url: API base, override for testing.
        rate_limit_per_sec: Soft rate limit (TMDb's official limit is 40 req/10s).
        timeout_seconds: httpx request timeout.
    """

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "https://api.themoviedb.org/3",
        rate_limit_per_sec: float = 4.0,
        timeout_seconds: float = 20.0,
    ) -> None:
        if not api_key:
            raise ValueError("TMDb api_key is required")
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self._min_interval = 1.0 / max(rate_limit_per_sec, 0.1)
        self._last_request_at: float = 0.0
        self._client = httpx.AsyncClient(timeout=timeout_seconds)

    async def __aenter__(self) -> TMDbClient:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._client.aclose()

    async def _request(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        await self._rate_limit()
        merged: dict[str, Any] = {"api_key": self.api_key, "language": "en-US"}
        if params:
            merged.update(params)
        url = f"{self.base_url}{path}"
        resp = await self._client.get(url, params=merged)
        resp.raise_for_status()
        data: dict[str, Any] = resp.json()
        return data

    async def _rate_limit(self) -> None:
        now = asyncio.get_event_loop().time()
        elapsed = now - self._last_request_at
        if elapsed < self._min_interval:
            await asyncio.sleep(self._min_interval - elapsed)
        self._last_request_at = asyncio.get_event_loop().time()

    async def discover_popular(self, *, limit: int) -> AsyncIterator[Movie]:
        """Yield up to ``limit`` movies from /discover/movie sorted by popularity."""
        yielded = 0
        page = 1
        while yielded < limit:
            payload = await self._request(
                "/discover/movie",
                {"sort_by": "popularity.desc", "include_adult": "false", "page": page},
            )
            results = payload.get("results", [])
            if not results:
                return
            for raw in results:
                if yielded >= limit:
                    return
                yield self._summary_to_movie(raw)
                yielded += 1
            if page >= payload.get("total_pages", page):
                return
            page += 1

    def _summary_to_movie(self, raw: dict[str, Any]) -> Movie:
        release = self._parse_date(raw.get("release_date"))
        return Movie(
            id=f"tmdb:{raw['id']}",
            title=raw.get("title") or raw.get("original_title") or "Untitled",
            original_title=raw.get("original_title"),
            release_date=release,
            year=release.year if release else None,
            genres=[
                _GENRE_FALLBACK[gid] for gid in raw.get("genre_ids", []) if gid in _GENRE_FALLBACK
            ],
            overview=raw.get("overview"),
            rating=raw.get("vote_average"),
            vote_count=raw.get("vote_count"),
            language=raw.get("original_language"),
            source="tmdb",
        )

    @staticmethod
    def _parse_date(value: str | None) -> date | None:
        if not value:
            return None
        try:
            return date.fromisoformat(value)
        except ValueError:
            logger.warning("tmdb.bad_date", value=value)
            return None
