"""POST /chat — the public entry point into the multi-agent graph."""

from __future__ import annotations

import uuid
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from cinemaiq.core import get_logger

from cinemaiq.agents.state import FinalAnswer, new_state

logger = get_logger(__name__)

router = APIRouter(tags=["chat"])


class ChatRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    max_turns: int = Field(default=8, ge=1, le=16)
    correlation_id: str | None = None


class ChatResponse(BaseModel):
    answer: str
    citations: list[dict[str, Any]]
    abstained: bool
    source: str  # "retrieved" | "model_knowledge" | "abstained"
    diagnostics: dict[str, Any]
    correlation_id: str


@router.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest, request: Request) -> ChatResponse:
    graph = getattr(request.app.state, "graph", None)
    if graph is None:
        raise HTTPException(503, "agent graph not initialized")

    cid = req.correlation_id or str(uuid.uuid4())
    state = new_state(req.query, max_turns=req.max_turns, correlation_id=cid)

    logger.info("chat.start", cid=cid, query=req.query[:80])

    config = {"configurable": {"thread_id": cid}}
    try:
        final_state: dict[str, Any] = await graph.ainvoke(state, config=config)
    except Exception as exc:  # noqa: BLE001
        logger.error("chat.graph_error", cid=cid, error=str(exc))
        raise HTTPException(500, f"agent graph error: {exc}") from exc

    final: FinalAnswer | None = final_state.get("final_answer")
    if final is None:
        raise HTTPException(500, "graph terminated without a final answer")

    logger.info("chat.done", cid=cid, abstained=final.abstained)

    return ChatResponse(
        answer=final.answer,
        citations=[c.model_dump() for c in final.citations],
        abstained=final.abstained,
        source=final.source,
        diagnostics=final.diagnostics,
        correlation_id=cid,
    )
