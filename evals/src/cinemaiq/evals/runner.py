"""Eval runner: golden → retrieval → (optional) generation → metrics → report.

Two paths:

1. **retrieval-only**: hits ``POST /search`` on the retrieval service, scores
   hit lists against ``expected_movie_ids``. No LLM needed. Always runs.

2. **+ ragas**: also asks the LLM to answer each question grounded in the
   retrieved context, then scores faithfulness + answer relevance. Opt-in
   via ``--with-llm``.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path

import httpx

from cinemaiq.core import configure_logging, get_logger
from cinemaiq.evals.golden import GoldenItem, load_golden_list
from cinemaiq.evals.ragas_metrics import Embedder, answer_relevance, faithfulness
from cinemaiq.evals.report import EvalRow, render_markdown_report
from cinemaiq.evals.retrieval_metrics import RetrievalScore, aggregate, score_retrieval
from cinemaiq.llm_clients import ChatMessage, VLLMChatClient

logger = get_logger(__name__)


_ANSWER_SYSTEM_PROMPT = (
    "Answer the user's movie question using ONLY the provided CONTEXT. "
    "If the context does not contain the answer, reply 'I don't know.' "
    "Keep responses to 1-3 sentences. Cite movie titles where relevant."
)


@dataclass
class RunConfig:
    golden_path: Path
    retrieval_url: str
    output_path: Path
    top_k: int = 5
    candidates_k: int = 20
    with_llm: bool = False
    inference_url: str | None = None
    inference_api_key: str = "local-dev"
    inference_model: str = "google/gemma-4-2b-it"


async def run(cfg: RunConfig) -> Path:
    configure_logging(level="INFO", fmt="pretty")
    golden = load_golden_list(cfg.golden_path)
    logger.info("eval.start", n=len(golden), retrieval=cfg.retrieval_url, with_llm=cfg.with_llm)

    async with httpx.AsyncClient(timeout=60.0) as http:
        rows = await _score_retrieval_all(golden, cfg, http)
        if cfg.with_llm and cfg.inference_url:
            await _score_ragas_all(rows, cfg)
        else:
            for r in rows:
                r.faithfulness = None
                r.answer_relevance = None

    summary = aggregate([r.retrieval for r in rows])
    out_path = render_markdown_report(
        rows=rows,
        summary=summary,
        config=cfg,
        output_path=cfg.output_path,
    )
    logger.info("eval.done", report=str(out_path), recall_at_k=summary.recall_at_k)
    return out_path


async def _score_retrieval_all(
    golden: list[GoldenItem],
    cfg: RunConfig,
    http: httpx.AsyncClient,
) -> list[EvalRow]:
    rows: list[EvalRow] = []
    for item in golden:
        try:
            resp = await http.post(
                f"{cfg.retrieval_url.rstrip('/')}/search",
                json={
                    "query": item.question,
                    "top_k": cfg.top_k,
                    "candidates_k": cfg.candidates_k,
                    "rerank": True,
                    "rewrite_query": cfg.with_llm,  # only rewrite if we know vLLM is up
                },
            )
            resp.raise_for_status()
        except Exception as exc:
            logger.warning("eval.retrieval_failed", id=item.id, error=str(exc))
            rows.append(
                EvalRow(
                    item=item,
                    retrieved_movie_ids=[],
                    contexts=[],
                    retrieval=score_retrieval(item.expected_movie_ids, [], k=cfg.top_k),
                    answer=None,
                    rewritten_query=None,
                    diagnostics={"error": str(exc)},
                )
            )
            continue

        body = resp.json()
        hits = body.get("hits", [])
        # de-dupe to movie ids in rank order
        seen: set[str] = set()
        ranked_movie_ids: list[str] = []
        contexts: list[str] = []
        for h in hits:
            mid = h["chunk"]["movie_id"]
            if mid not in seen:
                seen.add(mid)
                ranked_movie_ids.append(mid)
            contexts.append(h["chunk"]["text"])

        rows.append(
            EvalRow(
                item=item,
                retrieved_movie_ids=ranked_movie_ids,
                contexts=contexts,
                retrieval=score_retrieval(item.expected_movie_ids, ranked_movie_ids, k=cfg.top_k),
                answer=None,
                rewritten_query=body.get("rewritten_query"),
                diagnostics=body.get("diagnostics", {}),
            )
        )
    return rows


async def _score_ragas_all(rows: list[EvalRow], cfg: RunConfig) -> None:
    assert cfg.inference_url is not None
    async with VLLMChatClient(
        base_url=cfg.inference_url.rstrip("/"),
        api_key=cfg.inference_api_key,
        model=cfg.inference_model,
    ) as llm:
        embedder = Embedder(cfg.retrieval_url)
        try:
            for r in rows:
                r.answer = await _generate_answer(r, llm)
                if not r.contexts or not r.answer:
                    r.faithfulness = None
                    r.answer_relevance = None
                    continue
                context_blob = "\n\n".join(f"- {c}" for c in r.contexts)
                f_score, n_claims = await faithfulness(
                    answer=r.answer, context=context_blob, llm=llm
                )
                ar_score, n_qs = await answer_relevance(
                    question=r.item.question,
                    answer=r.answer,
                    llm=llm,
                    embed=embedder,
                )
                r.faithfulness = f_score
                r.answer_relevance = ar_score
                r.diagnostics["n_claims"] = n_claims
                r.diagnostics["n_generated_questions"] = n_qs
        finally:
            await embedder.aclose()


async def _generate_answer(row: EvalRow, llm: VLLMChatClient) -> str | None:
    if not row.contexts:
        return "I don't know."
    context_blob = "\n\n".join(f"- {c}" for c in row.contexts)
    try:
        resp = await llm.chat(
            [
                ChatMessage(role="system", content=_ANSWER_SYSTEM_PROMPT),
                ChatMessage(
                    role="user",
                    content=f"CONTEXT:\n{context_blob}\n\nQUESTION:\n{row.item.question}",
                ),
            ],
            temperature=0.2,
            max_tokens=256,
        )
    except Exception as exc:
        logger.warning("eval.answer_failed", id=row.item.id, error=str(exc))
        return None
    return resp.content.strip()


def run_sync(cfg: RunConfig) -> Path:
    return asyncio.run(run(cfg))


__all__ = ["EvalRow", "RetrievalScore", "RunConfig", "run", "run_sync"]
