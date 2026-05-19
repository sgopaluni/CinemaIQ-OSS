"""E2e test for POST /chat using a stub graph."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

from cinemaiq.agents.main import app
from cinemaiq.agents.state import FinalAnswer


@pytest.fixture()
def client_with_graph():
    """Return a TestClient where app.state.graph is a stub that returns immediately."""
    final = FinalAnswer(
        answer="The Godfather was directed by Francis Ford Coppola.",
        abstained=False,
        diagnostics={"turns": 3, "hits": 5, "grounded": True},
    )
    stub_state = {"final_answer": final}

    mock_graph = MagicMock()
    mock_graph.ainvoke = AsyncMock(return_value=stub_state)

    with TestClient(app, raise_server_exceptions=True) as c:
        app.state.graph = mock_graph
        yield c


def test_chat_returns_answer(client_with_graph: TestClient) -> None:
    resp = client_with_graph.post("/chat", json={"query": "Who directed The Godfather?"})
    assert resp.status_code == 200
    body = resp.json()
    assert "Coppola" in body["answer"]
    assert body["abstained"] is False
    assert "correlation_id" in body


def test_chat_missing_query(client_with_graph: TestClient) -> None:
    resp = client_with_graph.post("/chat", json={"query": ""})
    assert resp.status_code == 422
