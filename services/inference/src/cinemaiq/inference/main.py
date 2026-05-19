"""inference FastAPI app — OpenAI-compat proxy in front of vLLM."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel

from cinemaiq.core import configure_logging, get_logger
from cinemaiq.inference.adapters import VLLMUpstream
from cinemaiq.inference.api import openai_router
from cinemaiq.inference.config import InferenceSettings, get_settings
from cinemaiq.observability import setup_telemetry

logger = get_logger(__name__)


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str


class ReadyResponse(BaseModel):
    status: str
    service: str
    version: str
    upstream_reachable: bool
    upstream_url: str


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings: InferenceSettings = get_settings()
    configure_logging(level=settings.log_level, fmt=settings.log_format)
    setup_telemetry(
        app,
        service_name=settings.service_name,
        otlp_endpoint=settings.otel_exporter_otlp_endpoint,
    )

    upstream = VLLMUpstream(
        base_url=settings.vllm_base_url,
        api_key=settings.vllm_api_key,
    )
    app.state.vllm_upstream = upstream
    logger.info(
        "inference.startup",
        env=settings.env,
        upstream=settings.vllm_base_url,
        model=settings.vllm_model,
    )
    try:
        yield
    finally:
        await upstream.aclose()
        logger.info("inference.shutdown")


app = FastAPI(
    title="CinemaIQ Inference",
    description="OpenAI-compatible wrapper over vLLM with Bedrock fallback.",
    version="0.1.0",
    lifespan=lifespan,
)
app.include_router(openai_router)


@app.get("/health", response_model=HealthResponse, tags=["meta"])
async def health() -> HealthResponse:
    return HealthResponse(status="ok", service="inference", version="0.1.0")


@app.get("/ready", response_model=ReadyResponse, tags=["meta"])
async def ready() -> ReadyResponse:
    settings = get_settings()
    upstream: VLLMUpstream | None = getattr(app.state, "vllm_upstream", None)
    reachable = await upstream.healthcheck() if upstream else False
    return ReadyResponse(
        status="ready" if reachable else "degraded",
        service="inference",
        version="0.1.0",
        upstream_reachable=reachable,
        upstream_url=settings.vllm_base_url,
    )


def run() -> None:
    import uvicorn

    s = get_settings()
    uvicorn.run(
        "cinemaiq.inference.main:app",
        host="0.0.0.0",  # noqa: S104
        port=s.inference_port,
        log_config=None,
    )
