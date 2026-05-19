"""Unit tests for VLLMChatClient using a respx-mocked OpenAI-compat endpoint."""

from __future__ import annotations

import httpx
import pytest
import respx

from cinemaiq.llm_clients import ChatLLM, ChatMessage, VLLMChatClient
from cinemaiq.llm_clients.vllm import VLLMError


@pytest.mark.unit
def test_implements_chatllm_protocol() -> None:
    client = VLLMChatClient(
        base_url="http://localhost:8004/v1",
        api_key="local-dev",
        model="google/gemma-4-2b-it",
    )
    assert isinstance(client, ChatLLM)


@pytest.mark.unit
@respx.mock
async def test_chat_happy_path() -> None:
    respx.post("http://localhost:8004/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "cmpl-1",
                "object": "chat.completion",
                "model": "google/gemma-4-2b-it",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Hello, world."},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
            },
        )
    )
    async with VLLMChatClient(
        base_url="http://localhost:8004/v1",
        api_key="local-dev",
        model="google/gemma-4-2b-it",
    ) as client:
        resp = await client.chat([ChatMessage(role="user", content="Hi")])
    assert resp.content == "Hello, world."
    assert resp.input_tokens == 5
    assert resp.output_tokens == 3
    assert resp.stop_reason == "stop"


@pytest.mark.unit
@respx.mock
async def test_chat_4xx_does_not_retry() -> None:
    route = respx.post("http://localhost:8004/v1/chat/completions").mock(
        return_value=httpx.Response(400, text="bad model")
    )
    async with VLLMChatClient(
        base_url="http://localhost:8004/v1",
        api_key="x",
        model="m",
        max_attempts=3,
    ) as client:
        with pytest.raises(VLLMError, match="400"):
            await client.chat([ChatMessage(role="user", content="hi")])
    assert route.call_count == 1


@pytest.mark.unit
@respx.mock
async def test_chat_5xx_retries_then_succeeds() -> None:
    respx.post("http://localhost:8004/v1/chat/completions").mock(
        side_effect=[
            httpx.Response(503, text="overloaded"),
            httpx.Response(
                200,
                json={
                    "id": "cmpl-2",
                    "model": "m",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "ok"},
                            "finish_reason": "stop",
                        }
                    ],
                },
            ),
        ]
    )
    async with VLLMChatClient(
        base_url="http://localhost:8004/v1",
        api_key="x",
        model="m",
        max_attempts=3,
        retry_backoff_seconds=0.0,
    ) as client:
        resp = await client.chat([ChatMessage(role="user", content="hi")])
    assert resp.content == "ok"


@pytest.mark.unit
@respx.mock
async def test_chat_5xx_exhausts_attempts() -> None:
    respx.post("http://localhost:8004/v1/chat/completions").mock(
        return_value=httpx.Response(500, text="boom")
    )
    async with VLLMChatClient(
        base_url="http://localhost:8004/v1",
        api_key="x",
        model="m",
        max_attempts=2,
        retry_backoff_seconds=0.0,
    ) as client:
        with pytest.raises(VLLMError, match="2 attempts"):
            await client.chat([ChatMessage(role="user", content="hi")])
