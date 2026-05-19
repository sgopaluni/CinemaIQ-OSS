"""Bedrock chat client — Phase 4 implementation.

Phase 1 ships the interface and a NotImplementedError stub so callers can
type against `ChatLLM` and so workspace wiring is verifiable without an
AWS account.
"""

from __future__ import annotations

from cinemaiq.llm_clients.base import ChatMessage, ChatResponse


class BedrockChatClient:
    """Async client for the AWS Bedrock Runtime Converse API.

    Args:
        model_id: Bedrock model identifier (e.g. ``anthropic.claude-3-5-sonnet-20241022-v2:0``).
        region: AWS region (defaults to env ``AWS_REGION``).
    """

    def __init__(self, *, model_id: str, region: str | None = None) -> None:
        self.model_id = model_id
        self.region = region

    async def chat(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float = 0.2,
        max_tokens: int | None = None,
    ) -> ChatResponse:
        _ = (messages, temperature, max_tokens)
        raise NotImplementedError("BedrockChatClient.chat lands in Phase 4 — see CINEMAIQ_SPEC.md")
