"""Integration smoke test against the docker-compose stack.

Run after ``make docker-up`` finishes:

    pytest -m integration tests/integration/test_docker_stack.py
"""

from __future__ import annotations

import os

import httpx
import pytest

pytestmark = pytest.mark.integration

GATEWAY = os.environ.get("API_GATEWAY_URL", "http://localhost:8000")
RETRIEVAL = os.environ.get("RETRIEVAL_URL", "http://localhost:8001")
AGENTS = os.environ.get("AGENTS_URL", "http://localhost:8002")
MCP = os.environ.get("MCP_SERVER_URL", "http://localhost:8003")
INFERENCE = os.environ.get("INFERENCE_URL", "http://localhost:8004")
QDRANT = os.environ.get("QDRANT_URL", "http://localhost:6333")


@pytest.mark.parametrize(
    "base_url",
    [GATEWAY, RETRIEVAL, AGENTS, MCP, INFERENCE],
)
def test_service_health(base_url: str) -> None:
    resp = httpx.get(f"{base_url}/health", timeout=5.0)
    assert resp.status_code == 200, f"{base_url} not healthy: {resp.text}"


def test_qdrant_dashboard_reachable() -> None:
    resp = httpx.get(f"{QDRANT}/", timeout=5.0)
    assert resp.status_code == 200
