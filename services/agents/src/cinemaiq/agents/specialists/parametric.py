"""Parametric fallback node — answers from LLM training knowledge.

Activated by the supervisor when the retrieval confidence is too low to trust
the dataset (e.g., the movie/director is not in the ingested corpus). The LLM
answers from its parametric (training-time) knowledge and the response is
clearly tagged source="model_knowledge" so callers know citations are absent.

This is intentionally skip the critic loop — there are no retrieved passages
to ground-check against, so grounding verification would always fail.
"""

from __future__ import annotations

from typing import Any

from cinemaiq.core import get_logger
from cinemaiq.llm_clients import ChatLLM, ChatMessage

from cinemaiq.agents.state import AgentState, envelope

logger = get_logger(__name__)

_llm: ChatLLM | None = None


def set_llm(llm: ChatLLM) -> None:
    global _llm  # noqa: PLW0603
    _llm = llm


_SYSTEM = """\
You are CinemaIQ, an expert movie assistant with broad knowledge of world cinema.
The user's query could not be answered from the curated movie database, so you
are answering from your general training knowledge.

Guidelines:
- Answer helpfully and accurately based on what you know.
- Be clear about ratings, directors, cast, and release years when you mention them.
- Do NOT fabricate specific statistics (box office numbers, exact vote counts).
- Keep the answer concise: 2-4 sentences or a short structured list."""

_USER_TMPL = """\
Question: {query}

Note: This question is not covered by the curated database. Answer from your \
general movie knowledge. End your response with a brief note that this answer \
comes from the model's general knowledge rather than the curated dataset."""


async def parametric_node(state: AgentState) -> dict[str, Any]:
    """Answers directly from LLM knowledge, bypasses the critic loop."""
    llm = _llm
    query = state.get("query", "")
    cid = state.get("correlation_id", "")

    if llm is None:
        logger.error("parametric.no_llm")
        return {
            "draft_answer": "I don't have enough information to answer this question.",
            "answer_source": "model_knowledge",
            "transcript": [],
        }

    messages = [
        ChatMessage(role="system", content=_SYSTEM),
        ChatMessage(role="user", content=_USER_TMPL.format(query=query)),
    ]

    try:
        response = await llm.chat(messages, temperature=0.4, max_tokens=512)
        draft = response.content.strip()
    except Exception as exc:  # noqa: BLE001
        logger.warning("parametric.llm_error", error=str(exc))
        draft = "I encountered an error while generating a response from general knowledge."

    logger.info("parametric.draft", length=len(draft), cid=cid)

    msg = envelope(
        from_agent="recommender",
        to_agent="supervisor",
        intent="emit_final",
        payload={"source": "model_knowledge"},
        correlation_id=cid,
    )
    return {"draft_answer": draft, "answer_source": "model_knowledge", "transcript": [msg]}
