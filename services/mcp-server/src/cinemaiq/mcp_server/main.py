"""mcp-server FastAPI app — Phase 1 skeleton.

The MCP server runs over stdio for Claude Desktop integration. This FastAPI
companion exposes health/metrics for in-cluster supervision and will host the
SSE transport (stretch goal) in Phase 4.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel

from cinemaiq.core import configure_logging, get_logger
from cinemaiq.mcp_server.config import MCPServerSettings, get_settings
from cinemaiq.observability import setup_telemetry

logger = get_logger(__name__)


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings: MCPServerSettings = get_settings()
    configure_logging(level=settings.log_level, fmt=settings.log_format)
    setup_telemetry(
        app,
        service_name=settings.service_name,
        otlp_endpoint=settings.otel_exporter_otlp_endpoint,
    )
    logger.info("mcp-server.startup", env=settings.env)
    yield
    logger.info("mcp-server.shutdown")


app = FastAPI(
    title="CinemaIQ MCP Server",
    description="Movie-domain tools exposed over the Model Context Protocol.",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse, tags=["meta"])
async def health() -> HealthResponse:
    return HealthResponse(status="ok", service="mcp-server", version="0.1.0")


@app.get("/ready", response_model=HealthResponse, tags=["meta"])
async def ready() -> HealthResponse:
    return HealthResponse(status="ready", service="mcp-server", version="0.1.0")


def run() -> None:
    import uvicorn

    s = get_settings()
    uvicorn.run(
        "cinemaiq.mcp_server.main:app",
        host="0.0.0.0",  # noqa: S104
        port=s.mcp_server_port,
        log_config=None,
    )
