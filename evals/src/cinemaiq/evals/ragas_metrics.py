"""RAGAS-style faithfulness + answer relevance, implemented against our own LLM.

We re-implement the two RAGAS metrics that Phase 2 calls for instead of
pulling in the full ``ragas`` library — that library is heavy
(datasets/pyarrow/langchain) and assumes OpenAI by default. The methodology
matches the RAGAS paper (Es et al., 2023):

- **faithfulness**: extract atomic claims from the answer, ask the LLM
  whether each claim is supported by the retrieved context, return the
  fraction supported.
- **answer relevance**: ask the LLM to generate N plausible questions the
  answer could be a response to, then return the mean cosine similarity
  between each generated question's embedding and the original question's
  embedding.

Both metrics need an LLM. Answer relevance also needs an embedder. If
either is unavailable we return ``None`` so the report can render "n/a"
instead of a fake number.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass

import httpx

from cinemaiq.core import get_logger
from cinemaiq.llm_clients import ChatMessage, VLLMChatClient

logger = get_logger(__name__)


@dataclass(frozen=True)
class RagasScore:
    faithfulness: float | None
    answer_relevance: float | None
    n_claims: int | None = None
    n_generated_questions: int | None = None


_CLAIM_EXTRACTION_PROMPT = (
    "Extract the atomic factual claims from the ANSWER below. "
    "Return ONLY a JSON array of short claim strings, e.g. "
    '["Inception was released in 2010.", "Christopher Nolan directed Inception."]. '
    "No commentary, no markdown fences."
)

_FAITHFULNESS_JUDGE_PROMPT = (
    "You are checking whether a CLAIM is supported by the CONTEXT. "
    "Reply with ONLY a single word: 'yes' if the claim follows from the "
    "context, otherwise 'no'."
)

_QUESTION_GEN_PROMPT = (
    "Given the ANSWER below, generate {n} short, distinct questions that the "
    "answer could plausibly respond to. Return ONLY a JSON array of strings, "
    "no commentary, no markdown fences."
)


async def faithfulness(
    *,
    answer: str,
    context: str,
    llm: VLLMChatClient,
) -> tuple[float | None, int]:
    """Return (score in [0,1], number of claims judged). None if extraction failed."""
    claims = await _extract_claims(answer=answer, llm=llm)
    if not claims:
        return None, 0

    supported = 0
    for claim in claims:
        verdict = await _judge_claim(claim=claim, context=context, llm=llm)
        if verdict == "yes":
            supported += 1
    return supported / len(claims), len(claims)


async def answer_relevance(
    *,
    question: str,
    answer: str,
    llm: VLLMChatClient,
    embed: Embedder,
    n_generated: int = 5,
) -> tuple[float | None, int]:
    """Return (mean cosine similarity, number of generated questions)."""
    generated = await _generate_questions(answer=answer, n=n_generated, llm=llm)
    if not generated:
        return None, 0

    vectors = await embed.embed_query_batch([question, *generated])
    q_vec = vectors[0]
    sims = [_cosine(q_vec, v) for v in vectors[1:]]
    return sum(sims) / len(sims), len(generated)


# ---- helpers --------------------------------------------------------------


async def _extract_claims(*, answer: str, llm: VLLMChatClient) -> list[str]:
    try:
        resp = await llm.chat(
            [
                ChatMessage(role="system", content=_CLAIM_EXTRACTION_PROMPT),
                ChatMessage(role="user", content=f"ANSWER:\n{answer}"),
            ],
            temperature=0.0,
            max_tokens=512,
        )
    except Exception as exc:
        logger.warning("ragas.claim_extraction_failed", error=str(exc))
        return []
    return _parse_json_list(resp.content)


async def _judge_claim(*, claim: str, context: str, llm: VLLMChatClient) -> str:
    try:
        resp = await llm.chat(
            [
                ChatMessage(role="system", content=_FAITHFULNESS_JUDGE_PROMPT),
                ChatMessage(role="user", content=f"CONTEXT:\n{context}\n\nCLAIM:\n{claim}"),
            ],
            temperature=0.0,
            max_tokens=4,
        )
    except Exception as exc:
        logger.warning("ragas.judge_failed", error=str(exc), claim=claim[:80])
        return "no"
    return resp.content.strip().lower().split()[0] if resp.content.strip() else "no"


async def _generate_questions(*, answer: str, n: int, llm: VLLMChatClient) -> list[str]:
    try:
        resp = await llm.chat(
            [
                ChatMessage(role="system", content=_QUESTION_GEN_PROMPT.format(n=n)),
                ChatMessage(role="user", content=f"ANSWER:\n{answer}"),
            ],
            temperature=0.3,
            max_tokens=512,
        )
    except Exception as exc:
        logger.warning("ragas.question_gen_failed", error=str(exc))
        return []
    return _parse_json_list(resp.content)


def _parse_json_list(content: str) -> list[str]:
    """Tolerant JSON-list parser: strips ```json fences and extracts the first [ ... ] block."""
    text = content.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text.removeprefix("json").strip()
    start = text.find("[")
    end = text.rfind("]")
    if start == -1 or end == -1 or end <= start:
        return []
    try:
        parsed = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return []
    if not isinstance(parsed, list):
        return []
    return [str(x).strip() for x in parsed if str(x).strip()]


def _cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return 0.0 if na == 0.0 or nb == 0.0 else dot / (na * nb)


# ---- embedder seam (deliberately small) -----------------------------------


class Embedder:
    """HTTP embedder pointing at the retrieval service's /embed endpoint."""

    def __init__(self, retrieval_url: str) -> None:
        self.base_url = retrieval_url.rstrip("/")
        self._client = httpx.AsyncClient(timeout=60.0)

    async def aclose(self) -> None:
        await self._client.aclose()

    async def embed_query_batch(self, texts: list[str]) -> list[list[float]]:
        resp = await self._client.post(
            f"{self.base_url}/embed",
            json={"texts": texts, "normalize": True, "kind": "query"},
        )
        resp.raise_for_status()
        return resp.json()["vectors"]
