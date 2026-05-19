"""vLLM chat client.

Speaks the OpenAI-compatible chat completions API exposed by ``vllm serve``.
Used by the retrieval query-rewriter, the agents service, and the RAGAS
judge. Auth is a bearer token (vLLM's ``--api-key`` flag); for local dev a
sentinel like ``local-dev`` is fine.

The client is intentionally small — retries + timeouts + Pydantic parsing
of the response. Streaming is out of scope; agents that need it should hit
vLLM directly.
"""

from __future__ import annotations

import asyncio
from typing import Any

import httpx
from pydantic import BaseModel

from cinemaiq.llm_clients.base import ChatMessage, ChatResponse


class VLLMError(RuntimeError):
    """Raised when the upstream vLLM server returns a non-2xx after retries."""


class _Usage(BaseModel):
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None


class _Choice(BaseModel):
    index: int
    message: ChatMessage
    finish_reason: str | None = None


class _CompletionResponse(BaseModel):
    id: str
    model: str
    choices: list[_Choice]
    usage: _Usage | None = None


class VLLMChatClient:
    """OpenAI-compatible async client targeting a ``vllm serve`` endpoint.

    Args:
        base_url: e.g. ``http://inference:8004/v1`` or the raw vLLM upstream.
        api_key: Bearer token; pass through whatever ``--api-key`` was given to vLLM.
        model: Model id that vLLM was launched with (e.g. ``google/gemma-4-2b-it``).
        timeout_seconds: Total per-request timeout.
        max_attempts: Number of HTTP attempts before giving up (1 = no retry).
        retry_backoff_seconds: Initial backoff between retries (doubled each time).
    """

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        timeout_seconds: float = 60.0,
        max_attempts: int = 3,
        retry_backoff_seconds: float = 1.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.max_attempts = max_attempts
        self.retry_backoff_seconds = retry_backoff_seconds
        self._owned_client = client is None
        self._client = client or httpx.AsyncClient(timeout=timeout_seconds)

    async def __aenter__(self) -> VLLMChatClient:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        if self._owned_client:
            await self._client.aclose()

    async def chat(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float = 0.2,
        max_tokens: int | None = None,
    ) -> ChatResponse:
        """Send a chat completion request and return the parsed response.

        Retries 5xx and connection errors with exponential backoff; raises
        ``VLLMError`` after ``max_attempts``.
        """
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [m.model_dump(exclude_none=True) for m in messages],
            "temperature": temperature,
            "stream": False,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens

        headers = {"Authorization": f"Bearer {self.api_key}"}
        url = f"{self.base_url}/chat/completions"

        last_exc: Exception | None = None
        backoff = self.retry_backoff_seconds
        for attempt in range(1, self.max_attempts + 1):
            try:
                resp = await self._client.post(url, json=payload, headers=headers)
            except (httpx.ConnectError, httpx.ReadTimeout, httpx.RemoteProtocolError) as exc:
                last_exc = exc
            else:
                if resp.status_code < 500:
                    if resp.status_code >= 400:
                        raise VLLMError(f"vLLM {resp.status_code}: {resp.text[:500]}")
                    return self._parse(resp.json())
                last_exc = VLLMError(f"vLLM {resp.status_code}: {resp.text[:500]}")

            if attempt < self.max_attempts:
                await asyncio.sleep(backoff)
                backoff *= 2

        assert last_exc is not None
        raise VLLMError(f"vLLM unreachable after {self.max_attempts} attempts: {last_exc}")

    def _parse(self, body: dict[str, Any]) -> ChatResponse:
        parsed = _CompletionResponse.model_validate(body)
        choice = parsed.choices[0]
        return ChatResponse(
            content=choice.message.content,
            model=parsed.model,
            input_tokens=parsed.usage.prompt_tokens if parsed.usage else None,
            output_tokens=parsed.usage.completion_tokens if parsed.usage else None,
            stop_reason=choice.finish_reason,
        )
