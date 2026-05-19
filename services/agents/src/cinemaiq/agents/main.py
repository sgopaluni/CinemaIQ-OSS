"""CinemaIQ Agents — FastAPI app with LangGraph multi-agent system."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel

from cinemaiq.agents.adapters.retrieval import RetrievalAdapter
from cinemaiq.agents.api.chat import router as chat_router
from cinemaiq.agents.config import AgentsSettings, get_settings
from cinemaiq.agents.graph import build_graph
from cinemaiq.agents.langfuse_setup import build_tracer
from cinemaiq.core import configure_logging, get_logger
from cinemaiq.observability import setup_telemetry

logger = get_logger(__name__)


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str


class ReadyResponse(BaseModel):
    status: str
    service: str
    graph_ready: bool
    retrieval_url: str


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    s: AgentsSettings = get_settings()
    configure_logging(level=s.log_level, fmt=s.log_format)
    setup_telemetry(app, service_name=s.service_name, otlp_endpoint=s.otel_exporter_otlp_endpoint)

    # Langfuse tracer (no-op if keys absent)
    app.state.tracer = build_tracer(
        host=s.langfuse_host,
        public_key=s.langfuse_public_key,
        secret_key=s.langfuse_secret_key,
    )

    # Retrieval adapter (shared connection pool)
    adapter = RetrievalAdapter(s.retrieval_url)
    app.state.retrieval = adapter

    # Build and compile the LangGraph
    app.state.graph = build_graph(
        retrieval_adapter=adapter,
        inference_base_url=s.inference_url,
        inference_api_key=s.inference_api_key,
        inference_model=s.inference_model,
    )

    logger.info("agents.startup", env=s.env, retrieval=s.retrieval_url)
    yield

    await adapter.aclose()
    app.state.tracer.flush()
    logger.info("agents.shutdown")


app = FastAPI(
    title="CinemaIQ Agents",
    description="LangGraph supervisor + Researcher / Critic / Recommender specialists.",
    version="0.2.0",
    lifespan=lifespan,
)

app.include_router(chat_router)


@app.get("/health", response_model=HealthResponse, tags=["meta"])
async def health() -> HealthResponse:
    return HealthResponse(status="ok", service="agents", version="0.2.0")


@app.get("/ready", response_model=ReadyResponse, tags=["meta"])
async def ready() -> ReadyResponse:
    graph_ready = getattr(app.state, "graph", None) is not None
    s = get_settings()
    return ReadyResponse(
        status="ready" if graph_ready else "not_ready",
        service="agents",
        graph_ready=graph_ready,
        retrieval_url=s.retrieval_url,
    )


def run() -> None:
    import uvicorn

    s = get_settings()
    uvicorn.run("cinemaiq.agents.main:app", host="0.0.0.0", port=s.agents_port, log_config=None)  # noqa: S104
