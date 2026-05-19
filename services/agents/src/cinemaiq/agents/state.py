"""Graph state + A2A envelope types.

The state is what flows through every LangGraph node. Each specialist
reads state, performs its job, and returns a partial-state dict that
LangGraph merges back in. Keeping the state explicit (rather than letting
each node mutate a shared object) is what makes the graph testable.

A2A envelopes capture **every** inter-agent message so we can:
  - render a full trace to Langfuse,
  - replay a failed run from a checkpoint,
  - debug a hallucinated answer post-hoc by inspecting which agent said what.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Annotated, Any, Literal, TypedDict
from uuid import uuid4

from cinemaiq.core import Citation, RetrievalHit
from pydantic import BaseModel, Field


AgentName = Literal["supervisor", "researcher", "recommender", "critic", "user", "system"]
Intent = Literal[
    "research",
    "draft_answer",
    "critique",
    "revise_answer",
    "emit_final",
    "abstain",
    "parametric_fallback",
]


class A2AEnvelope(BaseModel):
    """Structured Agent-to-Agent message, persisted in the transcript."""

    correlation_id: str
    from_agent: AgentName
    to_agent: AgentName
    intent: Intent
    payload: dict[str, Any] = Field(default_factory=dict)
    ts: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class Critique(BaseModel):
    """The Critic's verdict on a draft answer."""

    is_grounded: bool
    issues: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)


class FinalAnswer(BaseModel):
    """The terminal state of the graph — what gets returned to the user."""

    answer: str
    citations: list[Citation] = Field(default_factory=list)
    abstained: bool = False
    source: Literal["retrieved", "model_knowledge", "abstained"] = "retrieved"
    diagnostics: dict[str, Any] = Field(default_factory=dict)


def _append(left: list[A2AEnvelope], right: list[A2AEnvelope]) -> list[A2AEnvelope]:
    """LangGraph reducer that appends to the transcript instead of overwriting."""
    return [*left, *right]


class AgentState(TypedDict, total=False):
    """LangGraph state.

    Keys here MUST be small / serializable — they get checkpointed to SQLite
    in dev and to Postgres in prod. Nested Pydantic models are fine because
    they have ``model_dump()``; numpy arrays / SDK clients are not fine.
    """

    correlation_id: str
    query: str
    transcript: Annotated[list[A2AEnvelope], _append]
    retrieved: list[RetrievalHit]
    draft_answer: str | None
    critique: Critique | None
    turn: int
    max_turns: int
    final_answer: FinalAnswer | None
    answer_source: str  # "retrieved" | "model_knowledge"


def new_state(query: str, *, max_turns: int = 8, correlation_id: str | None = None) -> AgentState:
    """Initial state at the start of a /chat request."""
    return AgentState(
        correlation_id=correlation_id or str(uuid4()),
        query=query.strip(),
        transcript=[],
        retrieved=[],
        draft_answer=None,
        critique=None,
        turn=0,
        max_turns=max_turns,
        final_answer=None,
        answer_source="retrieved",
    )


def envelope(
    *,
    from_agent: AgentName,
    to_agent: AgentName,
    intent: Intent,
    payload: dict[str, Any] | None = None,
    correlation_id: str,
) -> A2AEnvelope:
    return A2AEnvelope(
        correlation_id=correlation_id,
        from_agent=from_agent,
        to_agent=to_agent,
        intent=intent,
        payload=payload or {},
    )
