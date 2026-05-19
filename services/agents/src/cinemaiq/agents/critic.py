"""Critic node — judges whether the draft answer is grounded in the retrieved passages."""

from __future__ import annotations

import json
from typing import Any

from cinemaiq.agents.state import AgentState, Critique, envelope
from cinemaiq.core import RetrievalHit, get_logger
from cinemaiq.llm_clients import ChatLLM, ChatMessage

logger = get_logger(__name__)

_llm: ChatLLM | None = None


def set_llm(llm: ChatLLM) -> None:
    global _llm
    _llm = llm


_SYSTEM = """\
You are a strict fact-checker for a movie Q&A system.
Given a question, a draft answer, and retrieved passages, judge whether the answer is grounded.
Respond with ONLY valid JSON matching this schema:
{"is_grounded": bool, "issues": ["<issue1>", ...], "confidence": 0.0-1.0}
is_grounded = true means every claim in the answer appears in the passages.
issues = list of specific unsupported claims (empty if grounded).
confidence = your confidence in this verdict."""

_USER_TMPL = """\
Question: {query}

Draft answer: {draft}

Retrieved passages:
{passages}

Respond with JSON only."""


async def critic_node(state: AgentState) -> dict[str, Any]:
    llm = _llm
    draft = state.get("draft_answer", "")
    cid = state.get("correlation_id", "")

    if not draft:
        logger.warning("critic.no_draft", cid=cid)
        return {
            "critique": Critique(is_grounded=False, issues=["no draft answer"]),
            "transcript": [],
        }

    if llm is None:
        # No LLM — assume grounded so we don't loop forever
        logger.warning("critic.no_llm", cid=cid)
        return {
            "critique": Critique(is_grounded=True, issues=[], confidence=0.5),
            "transcript": [],
        }

    hits: list[RetrievalHit] = state.get("retrieved", [])
    passages = _format_passages(hits)

    messages = [
        ChatMessage(role="system", content=_SYSTEM),
        ChatMessage(
            role="user",
            content=_USER_TMPL.format(
                query=state.get("query", ""),
                draft=draft,
                passages=passages,
            ),
        ),
    ]

    try:
        response = await llm.chat(messages, temperature=0.0, max_tokens=256)
        raw = response.content.strip()
        # Strip markdown code fences if model wraps JSON
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        data = json.loads(raw)
        critique = Critique(
            is_grounded=bool(data.get("is_grounded", True)),
            issues=data.get("issues", []),
            confidence=float(data.get("confidence", 0.8)),
        )
    except Exception as exc:
        logger.warning("critic.parse_error", error=str(exc))
        critique = Critique(is_grounded=True, issues=[], confidence=0.5)

    logger.info(
        "critic.verdict", grounded=critique.is_grounded, issues=len(critique.issues), cid=cid
    )

    msg = envelope(
        from_agent="critic",
        to_agent="supervisor",
        intent="emit_final" if critique.is_grounded else "revise_answer",
        payload={"is_grounded": critique.is_grounded},
        correlation_id=cid,
    )
    return {"critique": critique, "transcript": [msg]}


def _format_passages(hits: list[RetrievalHit]) -> str:
    if not hits:
        return "(no passages)"
    return "\n\n".join(
        f"[{i}] {h.chunk.movie_id}: {h.chunk.text[:300]}" for i, h in enumerate(hits[:6], 1)
    )
