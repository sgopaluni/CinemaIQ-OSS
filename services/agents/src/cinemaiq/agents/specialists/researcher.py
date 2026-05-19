"""Researcher node — calls the retrieval service and populates state.retrieved."""

from __future__ import annotations

from typing import Any

from cinemaiq.core import RetrievalHit, get_logger

from cinemaiq.agents.adapters.retrieval import RetrievalAdapter
from cinemaiq.agents.state import AgentState, envelope

logger = get_logger(__name__)

# Module-level adapter — injected at graph build time via closure
_adapter: RetrievalAdapter | None = None


def set_adapter(adapter: RetrievalAdapter) -> None:
    global _adapter  # noqa: PLW0603
    _adapter = adapter


async def researcher_node(state: AgentState) -> dict[str, Any]:
    adapter = _adapter
    if adapter is None:
        logger.error("researcher.no_adapter")
        return {"retrieved": [], "transcript": []}

    query = state.get("query", "")
    cid = state.get("correlation_id", "")

    hits: list[RetrievalHit] = await adapter.search(
        query,
        top_k=10,
        candidates_k=30,
        rerank=True,
        rewrite_query=True,
    )

    logger.info("researcher.done", hits=len(hits), cid=cid)

    msg = envelope(
        from_agent="researcher",
        to_agent="supervisor",
        intent="draft_answer",
        payload={"hits_count": len(hits)},
        correlation_id=cid,
    )
    return {"retrieved": hits, "transcript": [msg]}
