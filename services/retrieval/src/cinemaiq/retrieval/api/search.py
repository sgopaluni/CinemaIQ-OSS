"""POST /search — full hybrid + rerank + (optional) rewrite pipeline."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from cinemaiq.core import RetrievalHit
from cinemaiq.retrieval.core import SearchPipeline, SearchRequest

router = APIRouter(tags=["search"])


class SearchFilters(BaseModel):
    movie_id: str | None = None
    movie_ids: list[str] | None = None
    section: str | None = Field(default=None, pattern="^(metadata|overview)$")
    year_gte: int | None = None
    year_lte: int | None = None
    genres_any: list[str] | None = None
    directors_any: list[str] | None = None
    language: str | None = None
    rating_gte: float | None = None

    def to_payload(self) -> dict[str, Any]:
        return {k: v for k, v in self.model_dump().items() if v is not None and v != []}


class SearchHttpRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=10, ge=1, le=50)
    candidates_k: int = Field(default=30, ge=1, le=200)
    filters: SearchFilters | None = None
    rerank: bool = True
    rewrite_query: bool = True


class SearchHttpResponse(BaseModel):
    hits: list[RetrievalHit]
    rewritten_query: str
    diagnostics: dict[str, Any]


@router.post("/search", response_model=SearchHttpResponse)
async def search(req: SearchHttpRequest, request: Request) -> SearchHttpResponse:
    pipeline: SearchPipeline | None = getattr(request.app.state, "pipeline", None)
    if pipeline is None:
        raise HTTPException(503, "retrieval pipeline not initialized")
    result = await pipeline.search(
        SearchRequest(
            query=req.query,
            top_k=req.top_k,
            candidates_k=req.candidates_k,
            filters=req.filters.to_payload() if req.filters else {},
            rerank=req.rerank,
            rewrite_query=req.rewrite_query,
        )
    )
    return SearchHttpResponse(
        hits=result.hits,
        rewritten_query=result.rewritten_query,
        diagnostics=result.diagnostics,
    )
