# Architecture Decision Records

CinemaIQ uses [MADR](https://adr.github.io/madr/) v3.0.0 for ADRs. Every architectural decision that meaningfully constrains future work gets a record here.

## Index

| # | Status | Title |
|---|---|---|
| [0001](./0001-langgraph-over-autogen.md) | Proposed | LangGraph as the agent-orchestration framework |
| [0002](./0002-vllm-as-default-server.md) | Proposed | vLLM as the default inference server |
| [0003](./0003-managed-nodegroups-over-karpenter.md) | Proposed | EKS managed node groups (no Karpenter) in the 7-day scope |

> Status moves from `Proposed` → `Accepted` once the corresponding phase ships.

## Template

Use this MADR v3 template for new ADRs. Copy it into a new file numbered sequentially (`NNNN-short-slug.md`).

```markdown
# {short title}

- Status: {proposed | accepted | deprecated | superseded by [ADR-NNNN](NNNN-...md)}
- Date: {YYYY-MM-DD}
- Deciders: {names}
- Tags: {comma-separated}

## Context and Problem Statement

{Two or three sentences describing the context and the problem we are solving.}

## Decision Drivers

- {driver 1}
- {driver 2}

## Considered Options

- {option 1}
- {option 2}
- {option 3}

## Decision Outcome

Chosen option: "{option}", because {one-sentence justification}.

### Positive Consequences

- {what gets easier}

### Negative Consequences

- {what gets harder}

## Pros and Cons of the Options

### {option 1}

- Good, because {…}
- Bad, because {…}

### {option 2}

- Good, because {…}
- Bad, because {…}

## Links

- {related ADRs, blog posts, docs}
```
