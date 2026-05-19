"""Backend-agnostic chat LLM Protocol.

Concrete clients (Bedrock, vLLM) implement `ChatLLM` so the agent and
retrieval layers don't need to know which backend they are calling.
"""

from __future__ import annotations

from typing import Literal, Protocol, runtime_checkable

from pydantic import BaseModel, Field

Role = Literal["system", "user", "assistant", "tool"]


class ChatMessage(BaseModel):
    role: Role
    content: str
    name: str | None = None


class ChatResponse(BaseModel):
    content: str
    model: str
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    stop_reason: str | None = None


@runtime_checkable
class ChatLLM(Protocol):
    """Minimal chat interface every backend must satisfy."""

    async def chat(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float = 0.2,
        max_tokens: int | None = None,
    ) -> ChatResponse: ...
