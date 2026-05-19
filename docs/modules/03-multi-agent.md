# Module 3 — Multi-Agent System

Code locations: `services/agents/`

## What was built

A LangGraph state graph that takes a user query and loops through Researcher → Recommender → Critic until the answer is grounded in retrieved evidence (or admits failure after `max_turns`).

**Nodes:**
- **Supervisor** — pure routing logic, no LLM, reads state and decides what to do next
- **Researcher** — calls the retrieval service, adds hits to state
- **Recommender** — calls the LLM to draft an answer from retrieved passages + any critique feedback
- **Critic** — calls the LLM to judge whether every claim in the draft is supported by passages
- **Emitter** — packages the final answer with citations

**Exposed via:** `POST /chat` on `agents:8002`

## Key decisions and why

### LangGraph over vanilla chains

LangGraph models workflows as state machines. Each node:
1. Receives the full `AgentState` dict as input
2. Returns a *partial dict* that LangGraph merges back (not a full replacement)

This means:
- State is serializable → checkpoint to SQLite (dev) or Postgres (prod)
- Every node is a plain Python function → unit-testable without a running LLM
- Cycles are first-class → the critic can reject and loop back to the recommender
- Human-in-the-loop: interrupt the graph on any edge, inject human input, resume

### The supervisor is pure logic — no LLM routing

```python
def _decide(state, turn, max_turns):
    if turn >= max_turns:      return "abstain"
    if not state["retrieved"]: return "research"
    if state["draft_answer"] is None: return "draft_answer"
    if state["critique"] is None:     return "critique"
    if state["critique"].is_grounded: return "emit_final"
    return "revise_answer"
```

Deterministic routing is cheaper (no LLM call), faster, and easier to test. The supervisor only needs an LLM if routing depends on understanding the *content* of the answer — ours doesn't.

### The `_append` reducer — never overwrite the transcript

```python
class AgentState(TypedDict, total=False):
    transcript: Annotated[list[A2AEnvelope], _append]
```

When a node returns `{"transcript": [new_msg]}`, LangGraph calls `_append(old_list, [new_msg])` instead of overwriting. Every inter-agent message accumulates. The final state contains the complete conversation history for debugging and Langfuse tracing.

### A2A envelopes as a first-class type

```python
class A2AEnvelope(BaseModel):
    correlation_id: str
    from_agent: AgentName
    to_agent: AgentName
    intent: Intent
    payload: dict[str, Any]
    ts: datetime
```

Every handoff between nodes produces one envelope. Purposes:
- Complete audit trail (who said what, when, with what payload)
- Replay: the checkpoint + transcript can reconstruct any failed run
- Langfuse traces: convert each envelope to a span with the right parent

### Critic loop catches hallucinations before they reach users

The critic receives the draft answer and the retrieved passages and asks the LLM:

> "Is every claim in this draft supported by the passages? Return JSON: `{is_grounded: bool, issues: [...]}`"

If not grounded, the issues (specific unsupported claims) are fed back to the recommender as critique context. This typically converges in one revision for model hallucinations — the model knows what it got wrong.

Edge case: the LLM often wraps JSON in markdown code fences (` ```json ... ``` `). The critic strips these before `json.loads()`. This is a recurring issue with structured output from open models.

### Dependency injection via module globals

LangGraph node functions are called with only the `AgentState` dict — you can't pass extra arguments. The pattern used:

```python
# researchers.py
_adapter: RetrievalAdapter | None = None
def set_adapter(adapter): global _adapter; _adapter = adapter
async def researcher_node(state): adapter = _adapter; ...
```

`set_adapter()` is called once in the graph's lifespan. The node function reads the module-level variable. This is intentional (not a code smell) — it's the clean solution for LangGraph's calling convention.

### Langfuse no-op tracer

```python
def build_tracer(*, host, public_key, secret_key):
    if not public_key or not secret_key:
        return _NoOpTracer()   # same interface, does nothing
    ...
```

The agent code calls `tracer.trace(...)` unconditionally. Whether Langfuse is configured or not is invisible to the calling code. This pattern (no-op behind a shared interface) is useful anywhere you have optional infrastructure dependencies.

## Failure modes to watch for

| Failure | Cause | Prevention |
|---------|-------|-----------|
| Graph runs forever | `max_turns` not set, critic always rejects | `max_turns=8` default, emitter abstains at limit |
| Critic JSON parse failure | LLM wraps JSON in code fences | Strip code fences before `json.loads()` |
| Module global not set | `set_adapter()` not called before first request | Check for `None` at top of node, log error, return empty |
