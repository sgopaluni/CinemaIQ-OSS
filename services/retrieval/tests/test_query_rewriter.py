"""Unit tests for the query rewriter (identity + LLM-backed with mocked vLLM)."""

from __future__ import annotations

import httpx
import pytest
import respx

from cinemaiq.llm_clients import VLLMChatClient
from cinemaiq.retrieval.core.query_rewriter import IdentityRewriter, LLMQueryRewriter


@pytest.mark.unit
async def test_identity_rewriter_passes_through() -> None:
    r = IdentityRewriter()
    assert await r.rewrite("  Inception by Christopher Nolan  ") == "Inception by Christopher Nolan"


@pytest.mark.unit
@respx.mock
async def test_llm_rewriter_uses_response_first_line() -> None:
    respx.post("http://inference:8004/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "x",
                "model": "gemma",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": '"Christopher Nolan dream films"\nextra',
                        },
                        "finish_reason": "stop",
                    }
                ],
            },
        )
    )
    async with VLLMChatClient(
        base_url="http://inference:8004/v1", api_key="x", model="gemma"
    ) as client:
        r = LLMQueryRewriter(client=client)
        out = await r.rewrite("Hey can you tell me what dream movies Nolan made?")
    assert out == "Christopher Nolan dream films"


@pytest.mark.unit
@respx.mock
async def test_llm_rewriter_falls_back_on_upstream_error() -> None:
    respx.post("http://inference:8004/v1/chat/completions").mock(
        return_value=httpx.Response(500, text="boom")
    )
    async with VLLMChatClient(
        base_url="http://inference:8004/v1",
        api_key="x",
        model="gemma",
        max_attempts=1,
    ) as client:
        r = LLMQueryRewriter(client=client)
        out = await r.rewrite("original query")
    assert out == "original query"


@pytest.mark.unit
async def test_llm_rewriter_empty_input_short_circuits() -> None:
    # No respx mock — confirms we don't call the LLM at all for empty input.
    async with VLLMChatClient(
        base_url="http://inference:8004/v1", api_key="x", model="gemma"
    ) as client:
        r = LLMQueryRewriter(client=client)
        assert await r.rewrite("   ") == ""
