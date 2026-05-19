# cinemaiq-observability

Thin helpers so each service wires up tracing, metrics, and Langfuse with one
call:

```python
from cinemaiq.observability import setup_telemetry

setup_telemetry(app, service_name="retrieval")
```

What `setup_telemetry` does:

- Instruments the FastAPI app with OpenTelemetry.
- Configures the OTLP exporter from `OTEL_EXPORTER_OTLP_ENDPOINT` (no-op if unset).
- Mounts `/metrics` for Prometheus scraping.
- Returns a Langfuse client (or a no-op shim if keys are missing).
