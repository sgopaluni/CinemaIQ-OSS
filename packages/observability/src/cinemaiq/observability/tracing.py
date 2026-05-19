"""OpenTelemetry tracer configuration.

`configure_tracing` is best-effort: missing collectors degrade silently to a
no-op exporter, which keeps the local docker-compose stack runnable without
Jaeger/Tempo.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from fastapi import FastAPI


def configure_tracing(service_name: str, otlp_endpoint: str | None = None) -> None:
    """Configure a global tracer provider for this process.

    Args:
        service_name: Resource attribute attached to every span.
        otlp_endpoint: If set, spans are exported via OTLP/HTTP. Otherwise
            a no-op span processor is installed.
    """
    from opentelemetry import trace
    from opentelemetry.sdk.resources import SERVICE_NAME, Resource
    from opentelemetry.sdk.trace import TracerProvider

    resource = Resource.create({SERVICE_NAME: service_name})
    provider = TracerProvider(resource=resource)

    if otlp_endpoint:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=otlp_endpoint)))

    trace.set_tracer_provider(provider)


def instrument_fastapi(app: FastAPI) -> None:
    """Attach OTel middleware to a FastAPI app."""
    from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

    FastAPIInstrumentor.instrument_app(app)
