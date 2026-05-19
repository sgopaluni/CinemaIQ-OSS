"""Inference proxy unit tests with a mocked upstream."""

from __future__ import annotations

import httpx
import pytest
import respx
from fastapi.testclient import TestClient

from cinemaiq.inference.main import app


@pytest.mark.unit
def test_ready_reports_upstream_unreachable_when_no_vllm() -> None:
    with TestClient(app) as client:
        # Phase 1 docker-compose has no vLLM container, so upstream is unreachable.
        body = client.get("/ready").json()
        assert body["status"] == "degraded"
        assert body["upstream_reachable"] is False


@pytest.mark.unit
@respx.mock
def test_chat_completions_proxies_through() -> None:
    from cinemaiq.inference.config import get_settings

    upstream_url = get_settings().vllm_base_url.rstrip("/")
    upstream = respx.post(f"{upstream_url}/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "x",
                "model": "gemma",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "hi"},
                        "finish_reason": "stop",
                    }
                ],
            },
        )
    )
    with TestClient(app) as client:
        resp = client.post(
            "/v1/chat/completions",
            json={"model": "gemma", "messages": [{"role": "user", "content": "hi"}]},
        )
    assert resp.status_code == 200
    assert resp.json()["choices"][0]["message"]["content"] == "hi"
    assert upstream.called
