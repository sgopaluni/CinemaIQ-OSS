"""LangGraph StateGraph wiring for the CinemaIQ multi-agent system.

Graph topology:
  supervisor → researcher → supervisor (loop back)
  supervisor → recommender → supervisor
  supervisor → critic → supervisor
  supervisor → emitter (terminal)

The supervisor's conditional edge reads ``route()`` to decide which node runs
next. Every node is an async function that returns a partial AgentState dict.
"""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph

from cinemaiq.agents.adapters.inference import build_llm_client
from cinemaiq.agents.adapters.retrieval import RetrievalAdapter
from cinemaiq.agents.specialists import critic as crit_mod
from cinemaiq.agents.specialists import parametric as param_mod
from cinemaiq.agents.specialists import recommender as rec_mod
from cinemaiq.agents.specialists import researcher as res_mod
from cinemaiq.agents.specialists import supervisor as sup_mod
from cinemaiq.agents.specialists.recommender import build_citations
from cinemaiq.agents.state import AgentState, FinalAnswer, envelope
from cinemaiq.core import get_logger

logger = get_logger(__name__)


def _emitter_node(state: AgentState) -> dict[str, Any]:
    """Terminal node — packages the draft into a FinalAnswer."""
    cid = state.get("correlation_id", "")
    draft = state.get("draft_answer") or ""
    hits = state.get("retrieved", [])
    critique = state.get("critique")
    answer_source = state.get("answer_source", "retrieved")
    abstained = draft == "" or (
        critique is not None
        and not critique.is_grounded
        and state.get("turn", 0) >= state.get("max_turns", 8)
    )

    if abstained:
        answer = "I was unable to find sufficient grounded information to answer this question."
        source: str = "abstained"
    else:
        answer = draft
        source = answer_source

    final = FinalAnswer(
        answer=answer,
        citations=build_citations(hits) if source == "retrieved" else [],
        abstained=abstained,
        source=source,
        diagnostics={
            "turns": state.get("turn", 0),
            "hits": len(hits),
            "grounded": critique.is_grounded if critique else None,
            "source": source,
        },
    )
    msg = envelope(
        from_agent="system",
        to_agent="user",
        intent="emit_final",
        payload={"abstained": abstained},
        correlation_id=cid,
    )
    return {"final_answer": final, "transcript": [msg]}


def build_graph(
    *,
    retrieval_adapter: RetrievalAdapter,
    inference_base_url: str,
    inference_api_key: str,
    inference_model: str,
    checkpointer: Any | None = None,
) -> Any:
    """Build and compile the LangGraph StateGraph.

    Injects dependencies into the specialist modules via module-level setters
    so node functions stay plain async callables (easier to test).
    """
    llm = build_llm_client(
        base_url=inference_base_url,
        api_key=inference_api_key,
        model=inference_model,
    )
    res_mod.set_adapter(retrieval_adapter)
    rec_mod.set_llm(llm)
    crit_mod.set_llm(llm)
    param_mod.set_llm(llm)

    g: StateGraph[AgentState] = StateGraph(AgentState)

    g.add_node("supervisor", sup_mod.supervisor_node)
    g.add_node("researcher", res_mod.researcher_node)
    g.add_node("recommender", rec_mod.recommender_node)
    g.add_node("critic", crit_mod.critic_node)
    g.add_node("parametric", param_mod.parametric_node)
    g.add_node("emitter", _emitter_node)

    g.set_entry_point("supervisor")

    # After each specialist returns, loop back to supervisor for re-routing
    g.add_edge("researcher", "supervisor")
    g.add_edge("recommender", "supervisor")
    g.add_edge("critic", "supervisor")
    # Parametric bypasses the critic loop — no passages to ground-check against
    g.add_edge("parametric", "emitter")
    g.add_edge("emitter", END)

    # Supervisor decides which node to call next
    g.add_conditional_edges(
        "supervisor",
        sup_mod.route,
        {
            "researcher": "researcher",
            "recommender": "recommender",
            "critic": "critic",
            "parametric": "parametric",
            "emitter": "emitter",
        },
    )

    saver = checkpointer or MemorySaver()
    return g.compile(checkpointer=saver)
