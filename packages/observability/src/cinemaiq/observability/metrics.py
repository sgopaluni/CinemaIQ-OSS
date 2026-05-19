"""Prometheus exposition.

Each service mounts ``/metrics`` via `mount_prometheus(app)`. We reuse the
default registry so any library that emits Prometheus metrics is picked up
without extra wiring.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from fastapi import FastAPI


def mount_prometheus(app: FastAPI, *, path: str = "/metrics") -> None:
    """Mount the Prometheus exposition endpoint on a FastAPI app."""
    from fastapi import Response
    from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

    @app.get(path, include_in_schema=False)
    async def _metrics() -> Response:
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
