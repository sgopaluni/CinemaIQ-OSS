"""One-call wiring for tracing + metrics + Langfuse."""

from __future__ import annotations

from typing import TYPE_CHECKING

from cinemaiq.observability.metrics import mount_prometheus
from cinemaiq.observability.tracing import configure_tracing, instrument_fastapi

if TYPE_CHECKING:  # pragma: no cover
    from fastapi import FastAPI


def setup_telemetry(
    app: FastAPI,
    *,
    service_name: str,
    otlp_endpoint: str | None = None,
) -> None:
    """Wire tracing, metrics, and FastAPI instrumentation in one call."""
    configure_tracing(service_name=service_name, otlp_endpoint=otlp_endpoint)
    instrument_fastapi(app)
    mount_prometheus(app)
