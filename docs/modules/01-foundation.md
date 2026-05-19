# Module 1 — Foundation

Code locations: `packages/`, `data/`, `infra/docker/`

## What was built

The scaffolding every other module builds on:

- **uv workspace** — 10 packages in one repo, one lock file, one virtualenv
- **`cinemaiq-core`** — shared types (`Movie`, `MovieChunk`, `RetrievalHit`, `Citation`), structured logging, base settings
- **`cinemaiq-observability`** — OpenTelemetry setup wired into every FastAPI service
- **Data pipeline** — CLI (`cinemaiq-data ingest`) that fetches movies from samples / TMDb / IMDb, chunks them, embeds them via the retrieval service, and upserts to Qdrant
- **Docker stack** — single `docker compose up` starts all 5 services + Qdrant + Langfuse + OpenTelemetry Collector

## Key decisions and why

### uv over pip / Poetry

uv is a Rust-based package manager that resolves the full workspace in ~1 second (vs Poetry's 30–60s). The workspace feature (`[tool.uv.workspace]`) means one `uv sync` at the root installs all 10 packages. One lock file means no version drift between services.

### Namespace packages — no top-level `__init__.py`

Python namespace packages (PEP 420): if no `__init__.py` exists at `src/cinemaiq/`, Python treats `cinemaiq` as a namespace that multiple source trees can contribute to. All packages live under `cinemaiq.*` without conflict.

```
packages/core/src/cinemaiq/core/    → cinemaiq.core
services/agents/src/cinemaiq/agents → cinemaiq.agents
```

The consequence: `hatchling` must see `packages = ["src/cinemaiq"]` (not `["src/cinemaiq/core"]`) in each member's `pyproject.toml`.

### CPU-only torch on Linux

```toml
[tool.uv.sources]
torch = [{ index = "pytorch-cpu", marker = "platform_system == 'Linux'" }]

[[tool.uv.index]]
name = "pytorch-cpu"
url  = "https://download.pytorch.org/whl/cpu"
```

CUDA wheels (nvidia-cublas, triton, etc.) are 8+ GB. Services that need GPU (only retrieval, for bge models) run in Docker where they get the CPU wheel. Mac dev gets the default MPS-accelerated wheel. Zero per-service config.

### `--no-editable` in Dockerfiles

Editable installs create `.pth` files: `cinemaiq-core.pth` → `/repo/packages/core/src`. In the runtime Docker stage, `/repo` doesn't exist. `--no-editable` copies actual package files into `/opt/venv/lib/python3.11/site-packages/cinemaiq/`, which works without the source tree.

### RemoteEmbedder — host stays light

The data ingestion host doesn't load any ML models. `RemoteEmbedder` POSTs to `retrieval:8001/embed` to get vectors. The retrieval service is the single source of truth for embeddings — index-time and query-time vectors are guaranteed to use the same model.

## Failure modes encountered

| Failure | Cause | Fix |
|---------|-------|-----|
| `ModuleNotFoundError: cinemaiq` in containers | Editable install `.pth` pointed at `/repo` which doesn't exist in runtime stage | `uv sync --no-editable` in all Dockerfiles |
| `pytest` test name collision | Multiple `tests/test_health.py` files with same Python module name | Delete all `tests/__init__.py`, add `--import-mode=importlib` to pytest config |
| Docker disk full during build | CUDA wheels are 8+ GB | CPU-only torch source with Linux platform marker |
