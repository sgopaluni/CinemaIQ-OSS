"""Health/readiness smoke test for the inference wrapper."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from cinemaiq.inference.main import app


@pytest.mark.unit
def test_health_endpoint() -> None:
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["service"] == "inference"


@pytest.mark.unit
def test_ready_endpoint() -> None:
    with TestClient(app) as client:
        assert client.get("/ready").status_code == 200


@pytest.mark.unit
def test_metrics_endpoint() -> None:
    with TestClient(app) as client:
        assert client.get("/metrics").status_code == 200
