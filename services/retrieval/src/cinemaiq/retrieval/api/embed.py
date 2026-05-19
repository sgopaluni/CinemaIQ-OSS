"""POST /embed — batch embedding endpoint.

Used by the data ingestion CLI so the host doesn't need torch installed.
The retrieval service owns the model, so index-time and query-time vectors
come from the exact same code.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

router = APIRouter(tags=["embed"])


class EmbedRequest(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=256)
    normalize: bool = True
    kind: str = Field(
        default="passage",
        pattern="^(passage|query)$",
        description="bge-* models use a different prompt for queries vs passages.",
    )


class EmbedResponse(BaseModel):
    vectors: list[list[float]]
    model: str
    dim: int
    kind: str


@router.post("/embed", response_model=EmbedResponse)
async def embed(req: EmbedRequest, request: Request) -> EmbedResponse:
    embedder = getattr(request.app.state, "embedder", None)
    if embedder is None:
        raise HTTPException(503, "embedder not initialized")
    if req.kind == "query":
        vectors = embedder.embed_queries(list(req.texts), normalize=req.normalize)
    else:
        vectors = embedder.embed_passages(list(req.texts), normalize=req.normalize)
    return EmbedResponse(
        vectors=vectors,
        model=embedder.model_name,
        dim=embedder.dim,
        kind=req.kind,
    )
