"""Query rewriting via the inference wrapper (vLLM-served Gemma 4).

We deliberately keep the rewriter prompt tight: rewrite the user query into a
single, search-friendly query string, no commentary. If the LLM call fails,
fall back to the original query — query rewriting is an enhancement, not a
hard dependency, and we want retrieval to keep working when the inference
host is down (e.g. EC2 Spot interruption).
"""

from __future__ import annotations

from typing import Protocol

from cinemaiq.core import get_logger
from cinemaiq.llm_clients import ChatMessage, VLLMChatClient

logger = get_logger(__name__)


_SYSTEM_PROMPT = (
    "You rewrite user questions about movies into compact search queries.\n"
    "Strip greetings, filler, and meta-commentary; keep proper nouns, titles, "
    "years, directors, and genre terms.\n"
    "Reply with ONLY the rewritten query string on a single line. "
    "No quotes, no explanation."
)


class QueryRewriter(Protocol):
    async def rewrite(self, query: str) -> str: ...


class IdentityRewriter:
    """No-op rewriter. Used when the LLM is unavailable or rewriting is disabled."""

    async def rewrite(self, query: str) -> str:
        return query.strip()


class LLMQueryRewriter:
    """Calls vLLM (via the inference wrapper) to rewrite a user query.

    Args:
        client: A ``VLLMChatClient`` instance.
        max_tokens: Cap on rewritten output length.
        temperature: Low — we want determinism.
    """

    def __init__(
        self,
        *,
        client: VLLMChatClient,
        max_tokens: int = 64,
        temperature: float = 0.1,
    ) -> None:
        self._client = client
        self._max_tokens = max_tokens
        self._temperature = temperature

    async def rewrite(self, query: str) -> str:
        cleaned = query.strip()
        if not cleaned:
            return cleaned
        try:
            resp = await self._client.chat(
                [
                    ChatMessage(role="system", content=_SYSTEM_PROMPT),
                    ChatMessage(role="user", content=cleaned),
                ],
                temperature=self._temperature,
                max_tokens=self._max_tokens,
            )
        except Exception as exc:
            logger.warning("query_rewriter.fallback", error=str(exc))
            return cleaned

        rewritten = resp.content.strip().splitlines()[0].strip().strip('"').strip("'")
        # Guard against the model returning empty or only-whitespace.
        return rewritten or cleaned
