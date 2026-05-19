"""OpenAI-compatible passthrough routes.

The wrapper service speaks to callers (retrieval rewriter, agents, eval)
with one normalized auth header (``Authorization: Bearer $VLLM_API_KEY``)
and rewrites it to whatever the upstream expects. The Bedrock-fallback
seam exists for Phase 4; in Phase 2 we just proxy to vLLM.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request, Response

from cinemaiq.core import get_logger
from cinemaiq.inference.adapters import VLLMUpstream

router = APIRouter(prefix="/v1", tags=["openai"])
logger = get_logger(__name__)


def _get_upstream(request: Request) -> VLLMUpstream:
    upstream: VLLMUpstream | None = getattr(request.app.state, "vllm_upstream", None)
    if upstream is None:
        raise HTTPException(503, "vLLM upstream not configured")
    return upstream


@router.post("/chat/completions")
async def chat_completions(request: Request) -> Response:
    body: dict[str, Any] = await request.json()
    upstream = _get_upstream(request)
    try:
        resp = await upstream.chat_completion(body)
    except Exception as exc:
        logger.warning("inference.upstream_error", error=str(exc))
        raise HTTPException(502, f"upstream error: {exc}") from exc
    return Response(
        content=resp.content,
        status_code=resp.status_code,
        media_type=resp.headers.get("content-type", "application/json"),
    )


@router.get("/models")
async def models(request: Request) -> Response:
    upstream = _get_upstream(request)
    try:
        resp = await upstream.models()
    except Exception as exc:
        raise HTTPException(502, f"upstream error: {exc}") from exc
    return Response(
        content=resp.content,
        status_code=resp.status_code,
        media_type=resp.headers.get("content-type", "application/json"),
    )
