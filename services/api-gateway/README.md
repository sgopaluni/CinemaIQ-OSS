# api-gateway

User-facing FastAPI surface. Auth and request routing to internal services.

Phase 1: skeleton only — health / ready / metrics + the Swagger UI.
Phases 2–4 wire the gateway through to retrieval, agents, and inference.

```bash
uv run --package cinemaiq-api-gateway uvicorn cinemaiq.api_gateway.main:app --reload
```
