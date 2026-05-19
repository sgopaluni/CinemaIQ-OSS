"""Recommender node — drafts the answer using an LLM + retrieved context."""

from __future__ import annotations

import json
from typing import Any

from cinemaiq.core import Citation, RetrievalHit, get_logger
from cinemaiq.llm_clients import ChatLLM, ChatMessage

from cinemaiq.agents.state import AgentState, Critique, envelope

logger = get_logger(__name__)

_llm: ChatLLM | None = None


def set_llm(llm: ChatLLM) -> None:
    global _llm  # noqa: PLW0603
    _llm = llm


_SYSTEM = """\
You are CinemaIQ, an expert movie assistant.
Answer the user's question using ONLY the retrieved passages below.
Be concise but complete. If the passages don't contain enough information, say so.
Do NOT invent plot details or ratings not present in the passages."""

_USER_TMPL = """\
Question: {query}

Critic feedback (if any): {critique}

Retrieved passages:
{passages}

Provide a clear, grounded answer."""


async def recommender_node(state: AgentState) -> dict[str, Any]:
    llm = _llm
    if llm is None:
        logger.error("recommender.no_llm")
        return {"draft_answer": "I'm unable to answer right now.", "transcript": []}

    query = state.get("query", "")
    cid = state.get("correlation_id", "")
    hits: list[RetrievalHit] = state.get("retrieved", [])
    critique: Critique | None = state.get("critique")

    passages = _format_passages(hits)
    critique_text = ""
    if critique and not critique.is_grounded and critique.issues:
        critique_text = "Fix these issues: " + "; ".join(critique.issues)

    messages = [
        ChatMessage(role="system", content=_SYSTEM),
        ChatMessage(
            role="user",
            content=_USER_TMPL.format(
                query=query,
                critique=critique_text or "none",
                passages=passages,
            ),
        ),
    ]

    try:
        response = await llm.chat(messages, temperature=0.3, max_tokens=512)
        draft = response.content.strip()
    except Exception as exc:  # noqa: BLE001
        logger.warning("recommender.llm_error", error=str(exc))
        draft = "I encountered an error generating a response."

    logger.info("recommender.draft", length=len(draft), cid=cid)

    msg = envelope(
        from_agent="recommender",
        to_agent="supervisor",
        intent="critique",
        payload={"draft_length": len(draft)},
        correlation_id=cid,
    )
    return {"draft_answer": draft, "critique": None, "transcript": [msg]}


def _format_passages(hits: list[RetrievalHit]) -> str:
    if not hits:
        return "(no passages retrieved)"
    parts = []
    for i, h in enumerate(hits[:8], 1):
        parts.append(f"[{i}] movie_id={h.chunk.movie_id!r}  section={h.chunk.section}\n{h.chunk.text}")
    return "\n\n".join(parts)


def build_citations(hits: list[RetrievalHit]) -> list[Citation]:
    seen: set[str] = set()
    citations: list[Citation] = []
    for h in hits:
        mid = h.chunk.movie_id
        if mid not in seen:
            seen.add(mid)
            citations.append(Citation(movie_id=mid, title=mid, chunk_id=h.chunk.chunk_id))
    return citations
