# LangGraph as the agent-orchestration framework

- Status: proposed
- Date: 2026-05-16
- Deciders: charan
- Tags: agents, orchestration

## Context and Problem Statement

CinemaIQ needs an orchestration framework for its multi-agent system (Supervisor + Researcher + Critic + Recommender). The framework must support cyclic state machines, checkpointed state, and clean integration with structured tracing.

## Considered Options

- LangGraph
- AutoGen
- CrewAI
- Vanilla LangChain agents

## Decision Outcome

Chosen option: "LangGraph".

## Links

- [docs/architecture/02-multi-agent.md](../architecture/02-multi-agent.md)
