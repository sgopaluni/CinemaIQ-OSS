"""MCP tool definitions and implementations for the CinemaIQ movie domain.

Four tools over a shared httpx client that fans out to the retrieval service:
  - search_movies    : semantic + keyword search across the movie corpus
  - get_movie_details: fetch structured metadata for a known movie_id
  - get_reviews      : retrieve critic/user review passages for a movie
  - compare_films    : side-by-side comparison of two movies via retrieval
"""

from __future__ import annotations

import json
from typing import Any

import httpx
from mcp import types

from cinemaiq.core import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Tool schemas
# ---------------------------------------------------------------------------

TOOL_DEFS: list[types.Tool] = [
    types.Tool(
        name="search_movies",
        description=(
            "Semantic and keyword search over the CinemaIQ movie corpus. "
            "Returns ranked passages with movie_id, section, and relevance score."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Natural-language search query"},
                "top_k": {"type": "integer", "default": 8, "minimum": 1, "maximum": 20},
                "genre": {"type": "string", "description": "Optional genre filter (e.g. 'Drama')"},
                "year_gte": {"type": "integer", "description": "Earliest release year (inclusive)"},
                "year_lte": {"type": "integer", "description": "Latest release year (inclusive)"},
                "language": {
                    "type": "string",
                    "description": "ISO 639-1 language code (e.g. 'en')",
                },
                "rating_gte": {"type": "number", "description": "Minimum average rating (0-10)"},
            },
            "required": ["query"],
        },
    ),
    types.Tool(
        name="get_movie_details",
        description=(
            "Retrieve structured metadata (title, year, genres, directors, rating, overview) "
            "for a specific movie by movie_id."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "movie_id": {
                    "type": "string",
                    "description": "Stable movie identifier (e.g. 'tmdb:550' or 'imdb:tt0468569')",
                },
            },
            "required": ["movie_id"],
        },
    ),
    types.Tool(
        name="get_reviews",
        description="Fetch review passages for a movie. Returns up to top_k review chunks.",
        inputSchema={
            "type": "object",
            "properties": {
                "movie_id": {"type": "string"},
                "top_k": {"type": "integer", "default": 5, "minimum": 1, "maximum": 10},
            },
            "required": ["movie_id"],
        },
    ),
    types.Tool(
        name="compare_films",
        description=(
            "Compare two movies side-by-side. Retrieves metadata for each and returns "
            "a structured comparison of genres, ratings, directors, and overviews."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "movie_id_a": {"type": "string", "description": "First movie_id"},
                "movie_id_b": {"type": "string", "description": "Second movie_id"},
                "aspect": {
                    "type": "string",
                    "enum": ["all", "rating", "genre", "director", "overview"],
                    "default": "all",
                },
            },
            "required": ["movie_id_a", "movie_id_b"],
        },
    ),
]


# ---------------------------------------------------------------------------
# Implementations
# ---------------------------------------------------------------------------


class MovieToolHandler:
    """Dispatches MCP tool calls to the retrieval service."""

    def __init__(self, retrieval_url: str, *, timeout: float = 15.0) -> None:
        self._url = retrieval_url.rstrip("/")
        self._client = httpx.AsyncClient(base_url=self._url, timeout=timeout)

    async def aclose(self) -> None:
        await self._client.aclose()

    async def dispatch(self, name: str, args: dict[str, Any]) -> list[types.TextContent]:
        try:
            if name == "search_movies":
                result = await self._search_movies(args)
            elif name == "get_movie_details":
                result = await self._get_movie_details(args)
            elif name == "get_reviews":
                result = await self._get_reviews(args)
            elif name == "compare_films":
                result = await self._compare_films(args)
            else:
                result = {"error": f"unknown tool: {name}"}
        except Exception as exc:
            logger.warning("mcp.tool_error", name=name, error=str(exc))
            result = {"error": str(exc)}

        return [types.TextContent(type="text", text=json.dumps(result, indent=2))]

    # --- individual tool implementations ------------------------------------

    async def _search_movies(self, args: dict[str, Any]) -> dict[str, Any]:
        filters: dict[str, Any] = {}
        if args.get("genre"):
            filters["genres_any"] = [args["genre"]]
        for key in ("year_gte", "year_lte", "language", "rating_gte"):
            if args.get(key) is not None:
                filters[key] = args[key]

        payload: dict[str, Any] = {
            "query": args["query"],
            "top_k": args.get("top_k", 8),
            "rerank": True,
            "rewrite_query": True,
        }
        if filters:
            payload["filters"] = filters

        resp = await self._client.post("/search", json=payload)
        resp.raise_for_status()
        body = resp.json()

        hits = body.get("hits", [])
        return {
            "query": args["query"],
            "rewritten_query": body.get("rewritten_query", args["query"]),
            "hits": [
                {
                    "movie_id": h["chunk"]["movie_id"],
                    "section": h["chunk"]["section"],
                    "text": h["chunk"]["text"][:500],
                    "score": round(h.get("rerank_score") or h.get("score", 0), 4),
                }
                for h in hits
            ],
        }

    async def _get_movie_details(self, args: dict[str, Any]) -> dict[str, Any]:
        movie_id = args["movie_id"]
        resp = await self._client.post(
            "/search",
            json={
                "query": movie_id,
                "top_k": 1,
                "filters": {"movie_id": movie_id, "section": "metadata"},
                "rerank": False,
                "rewrite_query": False,
            },
        )
        resp.raise_for_status()
        body = resp.json()
        hits = body.get("hits", [])
        if not hits:
            return {"movie_id": movie_id, "found": False}
        payload = hits[0].get("chunk", {})
        return {"movie_id": movie_id, "found": True, "metadata": payload}

    async def _get_reviews(self, args: dict[str, Any]) -> dict[str, Any]:
        movie_id = args["movie_id"]
        top_k = args.get("top_k", 5)
        resp = await self._client.post(
            "/search",
            json={
                "query": f"reviews for {movie_id}",
                "top_k": top_k,
                "filters": {"movie_id": movie_id, "section": "review"},
                "rerank": False,
                "rewrite_query": False,
            },
        )
        resp.raise_for_status()
        body = resp.json()
        hits = body.get("hits", [])
        return {
            "movie_id": movie_id,
            "reviews": [
                {"text": h["chunk"]["text"][:600], "score": h.get("score", 0)} for h in hits
            ],
        }

    async def _compare_films(self, args: dict[str, Any]) -> dict[str, Any]:
        id_a, id_b = args["movie_id_a"], args["movie_id_b"]
        aspect = args.get("aspect", "all")

        details_a = await self._get_movie_details({"movie_id": id_a})
        details_b = await self._get_movie_details({"movie_id": id_b})

        return {
            "aspect": aspect,
            "film_a": {"movie_id": id_a, "details": details_a},
            "film_b": {"movie_id": id_b, "details": details_b},
        }
