"""Async HTTP adapter to an upstream ``vllm serve`` endpoint.

Kept deliberately thin: a long-lived ``httpx.AsyncClient`` plus one
``forward`` method that posts an OpenAI-shaped body through. The wrapper
service rewrites the auth header before calling this; this layer doesn't
know about CinemaIQ auth.
"""

from __future__ import annotations

from typing import Any

import httpx

from cinemaiq.core import get_logger

logger = get_logger(__name__)


class VLLMUpstream:
    """Forwarder to the OpenAI-compatible vLLM upstream."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        timeout_seconds: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self._client = httpx.AsyncClient(timeout=timeout_seconds)

    async def aclose(self) -> None:
        await self._client.aclose()

    async def chat_completion(self, body: dict[str, Any]) -> httpx.Response:
        return await self._client.post(
            f"{self.base_url}/chat/completions",
            json=body,
            headers={"Authorization": f"Bearer {self.api_key}"},
        )

    async def models(self) -> httpx.Response:
        return await self._client.get(
            f"{self.base_url}/models",
            headers={"Authorization": f"Bearer {self.api_key}"},
        )

    async def healthcheck(self) -> bool:
        try:
            resp = await self._client.get(f"{self.base_url}/models", timeout=5.0)
        except httpx.RequestError as exc:
            logger.debug("vllm_upstream.unreachable", error=str(exc))
            return False
        return resp.status_code < 500
