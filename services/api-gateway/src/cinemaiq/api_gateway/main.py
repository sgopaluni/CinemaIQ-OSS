"""api-gateway FastAPI app.

Phase 1: stubs only. Health, readiness, metrics endpoints and the OpenAPI
surface — no routes to downstream services yet.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel

from cinemaiq.api_gateway.config import GatewaySettings, get_settings
from cinemaiq.core import configure_logging, get_logger
from cinemaiq.observability import setup_telemetry

logger = get_logger(__name__)


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings: GatewaySettings = get_settings()
    configure_logging(level=settings.log_level, fmt=settings.log_format)
    setup_telemetry(
        app,
        service_name=settings.service_name,
        otlp_endpoint=settings.otel_exporter_otlp_endpoint,
    )
    logger.info("api-gateway.startup", env=settings.env)
    yield
    logger.info("api-gateway.shutdown")


app = FastAPI(
    title="CinemaIQ API Gateway",
    description="User-facing surface for the CinemaIQ multi-agent RAG system.",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse, tags=["meta"])
async def health() -> HealthResponse:
    """Liveness probe — process is up."""
    return HealthResponse(status="ok", service="api-gateway", version="0.1.0")


@app.get("/ready", response_model=HealthResponse, tags=["meta"])
async def ready() -> HealthResponse:
    """Readiness probe — Phase 1 always ready; Phase 2 will check downstreams."""
    return HealthResponse(status="ready", service="api-gateway", version="0.1.0")


def run() -> None:
    """Entry point for `cinemaiq-api-gateway`."""
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "cinemaiq.api_gateway.main:app",
        host="0.0.0.0",  # noqa: S104 — bind for containerized service
        port=settings.api_gateway_port,
        log_config=None,
    )
