# 02 — Multi-agent orchestration

> TODO (Phase 7): LangGraph state graph, A2A envelope schema, tool registry, failure-handling and turn-budget strategy.

This document will cover:

- The LangGraph state graph: Supervisor + Researcher + Critic + Recommender.
- A2A-style structured envelope schema (`from_agent`, `to_agent`, `intent`, `payload`, `correlation_id`).
- Tool registry abstraction and how MCP tools plug in.
- Checkpointer choice (sqlite in dev, Postgres in prod).
- Failure modes: agent loops, turn-budget overrun, tool-call retries.
- Mermaid diagram of the agent topology and a sequence diagram of one end-to-end question.
