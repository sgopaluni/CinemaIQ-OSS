"""POST /rerank — cross-encoder reranking endpoint."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

router = APIRouter(tags=["rerank"])


class RerankRequest(BaseModel):
    query: str = Field(min_length=1)
    documents: list[str] = Field(min_length=1, max_length=128)
    top_k: int | None = Field(default=None, ge=1)


class RerankItem(BaseModel):
    index: int
    score: float
    text: str


class RerankResponse(BaseModel):
    results: list[RerankItem]
    model: str


@router.post("/rerank", response_model=RerankResponse)
async def rerank(req: RerankRequest, request: Request) -> RerankResponse:
    reranker = getattr(request.app.state, "reranker", None)
    if reranker is None:
        raise HTTPException(503, "reranker not initialized")
    results = reranker.rerank(req.query, list(req.documents), top_k=req.top_k)
    return RerankResponse(
        results=[RerankItem(index=r.index, score=r.score, text=r.text) for r in results],
        model=reranker.model_name,
    )
