"""Supervisor node — rule-based router that decides which node runs next.

The supervisor is intentionally simple: it reads the current state and emits
an ``Intent`` that LangGraph's conditional edge translates into a node name.
All routing logic lives here so it can be unit-tested without spinning up LLMs.
"""

from __future__ import annotations

from typing import Any

from cinemaiq.agents.state import (
    AgentName,
    AgentState,
    Intent,
    envelope,
)
from cinemaiq.core import get_logger

logger = get_logger(__name__)

# Which node to route to given a supervisor intent
INTENT_TO_NODE: dict[Intent, str] = {
    "research": "researcher",
    "draft_answer": "recommender",
    "critique": "critic",
    "revise_answer": "recommender",
    "emit_final": "emitter",
    "abstain": "emitter",
}


def supervisor_node(state: AgentState) -> dict[str, Any]:
    """Pure routing — returns a transcript entry + incremented turn count."""
    turn = state.get("turn", 0)
    max_turns = state.get("max_turns", 8)
    cid = state.get("correlation_id", "")

    intent = _decide(state, turn, max_turns)
    logger.info("supervisor.route", turn=turn, intent=intent, cid=cid)

    msg = envelope(
        from_agent="supervisor",
        to_agent=_target(intent),
        intent=intent,
        payload={"turn": turn},
        correlation_id=cid,
    )
    return {"transcript": [msg], "turn": turn + 1}


def route(state: AgentState) -> str:
    """LangGraph conditional edge: maps state → node name string."""
    turn = state.get("turn", 0)
    max_turns = state.get("max_turns", 8)
    intent = _decide(state, turn, max_turns)
    return INTENT_TO_NODE[intent]


def _decide(state: AgentState, turn: int, max_turns: int) -> Intent:
    if turn >= max_turns:
        return "abstain"
    if not state.get("retrieved"):
        return "research"
    if state.get("draft_answer") is None:
        return "draft_answer"
    critique = state.get("critique")
    if critique is None:
        return "critique"
    if critique.is_grounded or turn >= max_turns - 1:
        return "emit_final"
    return "revise_answer"


def _target(intent: Intent) -> AgentName:
    mapping: dict[Intent, AgentName] = {
        "research": "researcher",
        "draft_answer": "recommender",
        "critique": "critic",
        "revise_answer": "recommender",
        "emit_final": "system",
        "abstain": "system",
    }
    return mapping[intent]
