"""Inference adapter — thin factory around VLLMChatClient.

Phase 3 agents speak to the inference wrapper (port 8004) not directly to
vLLM (port 8000), so the fallback / auth logic stays in one place.
"""

from __future__ import annotations

from cinemaiq.llm_clients import ChatLLM, VLLMChatClient


def build_llm_client(
    *,
    base_url: str,
    api_key: str,
    model: str,
    timeout_seconds: float = 60.0,
    max_attempts: int = 3,
) -> ChatLLM:
    return VLLMChatClient(
        base_url=base_url,
        api_key=api_key,
        model=model,
        timeout_seconds=timeout_seconds,
        max_attempts=max_attempts,
    )
