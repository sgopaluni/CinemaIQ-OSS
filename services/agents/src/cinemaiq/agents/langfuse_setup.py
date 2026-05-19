"""Langfuse tracing helper — no-op when credentials are absent.

Wraps the Langfuse Python SDK so every other module can call
``get_tracer()`` without worrying about whether Langfuse is configured.
If ``LANGFUSE_PUBLIC_KEY`` / ``LANGFUSE_SECRET_KEY`` env vars are missing
the returned object is a no-op stub.
"""

from __future__ import annotations

from typing import Any

from cinemaiq.core import get_logger

logger = get_logger(__name__)


class _NoOpTracer:
    """Drop-in replacement when Langfuse is not configured."""

    def trace(self, **_: Any) -> "_NoOpSpan":  # noqa: ANN401
        return _NoOpSpan()

    def flush(self) -> None:
        pass


class _NoOpSpan:
    def span(self, **_: Any) -> "_NoOpSpan":  # noqa: ANN401
        return self

    def generation(self, **_: Any) -> "_NoOpSpan":  # noqa: ANN401
        return self

    def update(self, **_: Any) -> None:
        pass

    def end(self, **_: Any) -> None:
        pass

    def __enter__(self) -> "_NoOpSpan":
        return self

    def __exit__(self, *_: Any) -> None:
        pass


def build_tracer(
    *,
    host: str,
    public_key: str | None,
    secret_key: str | None,
    service_name: str = "agents",
) -> Any:
    if not public_key or not secret_key:
        logger.info("langfuse.disabled", reason="no credentials")
        return _NoOpTracer()

    try:
        from langfuse import Langfuse  # type: ignore[import-untyped]

        client = Langfuse(
            host=host,
            public_key=public_key,
            secret_key=secret_key,
        )
        logger.info("langfuse.enabled", host=host)
        return client
    except ImportError:
        logger.warning("langfuse.disabled", reason="langfuse package not installed")
        return _NoOpTracer()
