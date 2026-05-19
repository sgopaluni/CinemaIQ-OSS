# CinemaIQ

> A production-grade GenAI reference architecture demonstrated as a multi-agent RAG system over the movie domain.

[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](./LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue)]()
[![uv](https://img.shields.io/badge/package%20manager-uv-purple)]()

---

## What is this?

CinemaIQ answers questions like:

> *"What are the best psychological thrillers Christopher Nolan made before Inception, and how do critics compare them to his later work?"*

But the movie domain is just the vehicle. The real goal is a **fork-and-adapt reference architecture** for teams building production GenAI systems on AWS — covering the full lifecycle from data ingestion through multi-agent orchestration to cloud deployment.

**Implemented (Modules 1–4):**

| Module | What it covers |
|--------|---------------|
| [1 — Foundation](#module-1--foundation) | uv monorepo, shared types, data pipeline, Docker stack |
| [2 — Hybrid RAG](#module-2--hybrid-rag) | BM25 + dense retrieval, RRF fusion, cross-encoder reranking |
| [3 — Multi-Agent](#module-3--multi-agent-system) | LangGraph supervisor + Researcher / Recommender / Critic |
| [4 — MCP + Inference](#module-4--mcp--inference) | MCP tools for Claude Desktop, vLLM on EC2 Spot |

**Future updates (see [TODO.md](./TODO.md)):**
- Evaluation harness: RAGAS metrics, A/B harness, CI gate
- EKS + Helm: managed nodegroups, IRSA, GPU autoscaling
- Architecture docs with Mermaid diagrams, ADRs

---

## Architecture

```
User Query
    │
    ▼
api-gateway:8000         (FastAPI, request routing)
    │
    ├──► agents:8002     (LangGraph multi-agent graph)
    │         │
    │         ├──► retrieval:8001   (Hybrid RAG pipeline)
    │         │         ├── Qdrant  (vector DB, dense search)
    │         │         └── BM25    (keyword search, in-memory)
    │         │
    │         └──► inference:8004   (vLLM proxy / Bedrock fallback)
    │                   └── vLLM on EC2 g5.xlarge Spot
    │
    └──► mcp-server:8003 (MCP tools for Claude Desktop, stdio transport)
```

Every service has `/health`, `/ready`, `/metrics` endpoints and emits OpenTelemetry traces. Langfuse captures LLM-level traces with prompt + token counts.

---

## Quick start

**Prerequisites:** Docker, [uv](https://docs.astral.sh/uv/), Python 3.11+

### Option A — Minimal test (retrieval only, ~2 GB RAM)

The fastest way to try it. Starts only Qdrant + the retrieval service. No LLM required.

```bash
git clone https://github.com/your-org/cinemaiq
cd cinemaiq
cp .env.example .env

# Start Qdrant + retrieval and run sample queries interactively
./scripts/test-local.sh

# Or ask a specific question directly
./scripts/test-local.sh "best psychological thrillers by Christopher Nolan"

# Stop when done
./scripts/test-local.sh --stop
```

The script starts the services, waits for them to be ready, runs a few sample queries, then drops into an interactive prompt. First run takes ~60 seconds to load the BGE embedding model from cache.

### Option B — Full stack (all services + LLM)

Requires an LLM endpoint — either [Ollama](https://ollama.com) running locally or an AWS account for Bedrock.

```bash
cp .env.example .env
# Edit .env: set VLLM_BASE_URL and VLLM_MODEL to point at your LLM

# Start everything
docker compose -f infra/docker/docker-compose.yml up -d

# Ingest sample data (61 movies bundled in data/samples/)
docker compose --profile ingest -f infra/docker/docker-compose.yml run --rm data

# Ask a question through the full agent pipeline
curl -s -X POST http://localhost:8002/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "What are the best Christopher Nolan films and why?"}' | jq .
```

**With Ollama:** pull `gemma4:latest` or any model, then set `VLLM_BASE_URL=http://host.docker.internal:11434/v1` and `VLLM_MODEL=gemma4:latest` in `.env`.

### Run tests

```bash
uv sync
uv run pytest
```

---

## Repository layout

```
cinemaiq/
├── packages/
│   ├── core/           # Shared types (Movie, RetrievalHit, Citation), logging, settings
│   ├── llm-clients/    # ChatLLM protocol + VLLMChatClient + BedrockChatClient
│   └── observability/  # OpenTelemetry setup, Prometheus metric helpers
│
├── services/
│   ├── api-gateway/    # Public-facing FastAPI proxy (port 8000)
│   ├── retrieval/      # Hybrid RAG pipeline: BM25 + dense + RRF + reranker (port 8001)
│   ├── agents/         # LangGraph multi-agent graph + POST /chat (port 8002)
│   ├── mcp-server/     # MCP stdio server with 4 movie-domain tools (port 8003)
│   └── inference/      # vLLM proxy + Bedrock fallback (port 8004)
│
├── data/               # Ingestion CLI: samples / TMDb / IMDb, chunker, embedder, indexer
├── evals/              # Golden dataset (20 Q&A pairs), RAGAS metrics, eval runner
│
├── infra/
│   ├── docker/         # docker-compose.yml — full local stack
│   ├── helm/           # Helm umbrella chart + subcharts (Module 6)
│   ├── scripts/        # bootstrap-eks.sh, tear-down.sh, Spot up/down
│   └── terraform/
│       ├── dev/        # EKS + VPC (Module 6)
│       └── inference-ec2-spot/  # g5.xlarge Spot instance running vLLM
│
├── docs/
│   ├── modules/        # Design explanations per module (the "why")
│   └── architecture/   # Deep-dives per component
│
└── TODO.md                # Modules 5–7 task list with file targets
```

---

## Module 1 — Foundation

**Goal:** A single repository that installs as one coherent system, with shared types and conventions every service follows.

### uv workspace — one lock file, 10 packages

```toml
# pyproject.toml (root)
[tool.uv.workspace]
members = ["packages/core", "packages/llm-clients", "services/agents", ...]
```

`uv sync` installs all workspace members into one virtualenv. Every service always uses the same version of `cinemaiq-core`. No more "works in retrieval but breaks in agents" version drift.

### Namespace packages — `cinemaiq.*`

No top-level `__init__.py`. Python namespace packages (PEP 420) let multiple source trees contribute to the same top-level name:

```
packages/core/src/cinemaiq/core/...       → import cinemaiq.core
services/agents/src/cinemaiq/agents/...  → import cinemaiq.agents
```

### CPU-only PyTorch in containers

Building on a Mac would pull CUDA wheels (~8 GB, useless on non-GPU machines). One line in `pyproject.toml` fixes it:

```toml
[tool.uv.sources]
torch = [{ index = "pytorch-cpu", marker = "platform_system == 'Linux'" }]
```

Mac gets MPS-accelerated wheels. Linux containers get CPU-only. Zero per-service configuration.

### Docker multi-stage + `--no-editable`

```dockerfile
FROM python:3.11-slim AS builder
RUN uv sync --no-editable --no-dev   # installs into /opt/venv

FROM python:3.11-slim AS runtime
COPY --from=builder /opt/venv /opt/venv
# no source code, no uv, no build tools in the final image
```

`--no-editable` is the critical flag. Editable installs create `.pth` files pointing at `/repo`. The runtime stage doesn't have `/repo`. Non-editable copies the actual package files into the venv.

**Key files:** `pyproject.toml` (root), `packages/core/src/cinemaiq/core/types.py`, `data/src/cinemaiq/data/pipelines/`, `infra/docker/docker-compose.yml`

---

## Module 2 — Hybrid RAG

**Goal:** Return the most relevant passages for any movie query — by meaning *and* by keyword — then rerank for precision.

### Why not just dense embeddings?

Dense models (bge-large-en-v1.5) excel at semantic matching: "crime drama set in Sicily" → *The Godfather*. But they fail on exact terms: "Christopher Nolan" may not surface chunks containing exactly that string if director names aren't strongly separated in embedding space. BM25 catches exact terms perfectly. Run both.

### Reciprocal Rank Fusion (RRF)

```
score(doc) = Σ  1 / (k + rank_in_list)   for each ranked list
```

With k=60: rank 1 in any list → 1/61 ≈ 0.016. **Why ranks, not scores?** BM25 scores are unbounded (0–∞). Qdrant cosine scores are [0, 1]. You can't add apples and oranges. RRF uses only the rank position — score-agnostic by design.

### Two-stage retrieval: bi-encoder then cross-encoder

- **Bi-encoder (bge-large-en-v1.5):** Embeds query and document *separately*, computes cosine similarity. Fast — works on millions of docs.
- **Cross-encoder (bge-reranker-v2-m3):** Attends to query and document *jointly*. Slow but more accurate. Applied only to the top-30 candidates from RRF → produces final top-10.

This two-stage pattern (fast retrieval, slow reranking) is universal across modern information retrieval systems.

### Graceful degradation

The retrieval service probes the inference service on startup. If reachable → LLM query rewriter (expands "Nolan dark movies" → "Christopher Nolan dark thriller films"). If not → identity rewriter (returns query unchanged). The service always starts, no config flag needed.

**Pipeline:**
```
query → LLM rewrite → BGE embed ──────────────┐
                                               ├── RRF → BGE reranker → top-10
                    → BM25 search ─────────────┘
                    → Qdrant dense search ──────┘
```

**Key files:** `services/retrieval/src/cinemaiq/retrieval/core/pipeline.py`, `core/hybrid.py`, `adapters/qdrant_client.py`, `api/search.py`

---

## Module 3 — Multi-Agent System

**Goal:** A self-correcting agent loop that researches, drafts, critiques, and revises until the answer is grounded in retrieved evidence — or admits it can't answer.

### Why LangGraph?

LangGraph models workflows as explicit state machines. Each node is a function that receives the full state dict and returns a *partial dict* LangGraph merges back. This means:

- State is fully serializable → checkpoint to SQLite in dev, Postgres in prod
- Every node is independently unit-testable
- The graph can loop (critic rejects → recommender retries)
- Human-in-the-loop is trivial: add an interrupt on any edge

Compare to vanilla LangChain chains (A→B→C, no cycles) or AutoGen (conversational, harder to debug in production).

### State — the shared blackboard

```python
class AgentState(TypedDict, total=False):
    query: str
    transcript: Annotated[list[A2AEnvelope], _append]  # reducer: accumulates, never overwrites
    retrieved: list[RetrievalHit]
    draft_answer: str | None
    critique: Critique | None
    turn: int
    final_answer: FinalAnswer | None
```

`Annotated[list[A2AEnvelope], _append]` tells LangGraph to call `_append` instead of overwriting — every inter-agent message accumulates into a full audit trail.

### Graph topology

```
START → supervisor
supervisor ──(conditional edge)──► researcher   → supervisor
                                ► recommender  → supervisor
                                ► critic       → supervisor
                                ► parametric   → emitter → END
                                ► emitter      → END
```

The **supervisor is pure logic** — no LLM call. It reads state and routes based on what's missing and what's in the dataset.

The **critic** asks the LLM: *"Is every claim in this draft supported by the retrieved passages?"* If not, it returns specific unsupported claims and the recommender revises. This loop runs until grounded or `max_turns` is reached.

### Parametric fallback — graceful degradation

When the dataset doesn't cover the query (e.g., asking about a director with no films in the corpus), the supervisor detects low retrieval confidence (rerank score < 0.15) and routes to the **parametric node** instead of the recommender.

The parametric node answers from the LLM's training knowledge — no retrieved context, no critic loop. The response includes `source: "model_knowledge"` so callers know citations are absent.

```json
{
  "answer": "RRR (2022), directed by S.S. Rajamouli, is an action epic ...",
  "citations": [],
  "source": "model_knowledge",
  "abstained": false
}
```

**Design tradeoff:** For production systems with proprietary/fresh data, set `LOW_CONFIDENCE_THRESHOLD = 1.0` to disable parametric fallback entirely — all answers must be grounded in your corpus. For general-purpose deployments, the hybrid approach gives users useful answers even when the dataset has gaps, while the `source` field keeps the provenance transparent.

### A2A envelopes

Every inter-agent message is a structured `A2AEnvelope` (from\_agent, to\_agent, intent, payload, timestamp). These accumulate in `transcript` and give you a complete, replayable audit trail for every request.

**Key files:** `services/agents/src/cinemaiq/agents/state.py`, `graph.py`, `specialists/supervisor.py`, `specialists/critic.py`, `specialists/parametric.py`, `api/chat.py`

---

## Module 4 — MCP + Inference

### MCP Server

**What:** [Model Context Protocol](https://modelcontextprotocol.io/) tools over stdio transport. Any MCP-compatible host (Claude Desktop, Claude Code, IDE extensions) can call these tools without custom integration code.

**Why MCP matters:** Before MCP, each tool integration was a custom adapter — one for Claude, one for GPT, one for your IDE. MCP standardizes the protocol so you write the tool once and every compatible host uses it.

**4 tools, all delegating to the retrieval service:**

| Tool | Purpose |
|------|---------|
| `search_movies` | Semantic + keyword search with genre/year/rating filters |
| `get_movie_details` | Structured metadata for a known `movie_id` |
| `get_reviews` | Review passages for a specific movie |
| `compare_films` | Side-by-side comparison of two movies |

### Inference Layer

**What:** A FastAPI wrapper that normalises authentication and proxies to `vllm serve`, with a Bedrock fallback for when the GPU instance is unavailable.

**Model:** `google/gemma-4-E4B-it` — 4B instruction-tuned, ~8 GB VRAM at BF16, ungated (no HuggingFace token required).

**Why vLLM:**

| | vLLM | TGI | TensorRT-LLM | Bedrock |
|--|------|-----|--------------|---------|
| OpenAI-compat API | Native | Yes | No | Yes |
| Spot-safe (stateless) | Yes | Yes | No (engine rebuild) | N/A |
| Gemma 4 support | Yes | Yes | Manual | No |
| Dev complexity | Low | Low | High | None |

vLLM's **PagedAttention** manages the KV cache like OS virtual memory pages — multiple requests share GPU memory dynamically instead of pre-allocating a fixed block per request. Result: 5–20x throughput vs `transformers.generate()`.

**EC2 Spot:** `g5.xlarge` (1× NVIDIA A10G, 24 GB VRAM) at ~$0.40–0.60/hr vs ~$1/hr on-demand. Safe with Spot because vLLM is stateless — on interruption, the agent retries 3× with exponential backoff then fails over to Bedrock.

```bash
# Launch the Spot instance
make inference-spot-up

# Point .env at the instance IP, restart services
# Tear down when done
make inference-spot-down
```

**Key files:** `infra/terraform/inference-ec2-spot/`, `services/inference/`, `packages/llm-clients/src/cinemaiq/llm_clients/vllm.py`, `docs/architecture/03-inference.md`

---

## Key design decisions

Full ADRs are in `docs/decisions/`. The one-line version:

- **LangGraph over AutoGen** — explicit state graph is checkpointable and debuggable; AutoGen's conversational model is better for open-ended research but harder to replay failures
- **vLLM over TGI / TensorRT-LLM / NIM** — Spot-safe, Gemma 4 support, best PagedAttention throughput; TensorRT-LLM is the upgrade path when you lock the model shape
- **Hybrid retrieval over pure dense** — BM25 catches exact-keyword matches that dense embeddings miss; RRF fuses both without score normalization hacks
- **Parametric fallback with source tagging** — rather than returning "no results" for queries outside the dataset, the LLM answers from training knowledge and the response is tagged `source: "model_knowledge"`; production deployments can disable this with a single threshold constant
- **CPU-only torch in containers** — platform marker in `pyproject.toml` eliminates 8 GB of CUDA wheels from container builds
- **Managed nodegroups over Karpenter (Module 6)** — simpler for initial deployment; Karpenter adds Spot diversity and scale-to-zero at the cost of operational complexity

---

## Contributing

See [CONTRIBUTING.md](./CONTRIBUTING.md). Uses `ruff` for linting, `mypy` for type checking, `pytest` for tests. Run `uv run pre-commit install` to set up hooks.

## License

Apache 2.0 — see [LICENSE](./LICENSE).
