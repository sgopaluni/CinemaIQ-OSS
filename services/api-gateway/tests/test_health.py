"""Health/readiness smoke test using the FastAPI TestClient."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from cinemaiq.api_gateway.main import app


@pytest.mark.unit
def test_health_endpoint() -> None:
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["service"] == "api-gateway"


@pytest.mark.unit
def test_ready_endpoint() -> None:
    with TestClient(app) as client:
        resp = client.get("/ready")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ready"


@pytest.mark.unit
def test_metrics_endpoint() -> None:
    with TestClient(app) as client:
        resp = client.get("/metrics")
        assert resp.status_code == 200
