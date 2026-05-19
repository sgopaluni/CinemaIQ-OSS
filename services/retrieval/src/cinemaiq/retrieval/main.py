"""Retrieval FastAPI app — Phase 2.

On startup:
  1. Load the bge embedder + reranker (lazy: models load on first request).
  2. Initialize the Qdrant adapter and fetch the corpus into the in-memory BM25.
  3. Build a query rewriter — LLM-backed if INFERENCE_URL is reachable,
     identity fallback otherwise.
  4. Mount /embed, /rerank, /search.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI
from pydantic import BaseModel

from cinemaiq.core import configure_logging, get_logger
from cinemaiq.llm_clients import VLLMChatClient
from cinemaiq.observability import setup_telemetry
from cinemaiq.retrieval.adapters import BGEReranker, QdrantAdapter, SentenceTransformersEmbedder
from cinemaiq.retrieval.api import embed_router, rerank_router, search_router
from cinemaiq.retrieval.config import RetrievalSettings, get_settings
from cinemaiq.retrieval.core import BM25Index, IdentityRewriter, LLMQueryRewriter, SearchPipeline

logger = get_logger(__name__)


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str


class ReadyResponse(BaseModel):
    status: str
    service: str
    version: str
    qdrant_reachable: bool
    bm25_chunks: int
    rewriter: str


async def _maybe_build_rewriter(settings: RetrievalSettings) -> tuple[object, str]:
    """Return (rewriter, label). Falls back to identity if vLLM unreachable."""
    inference_url = settings.inference_url
    try:
        async with httpx.AsyncClient(timeout=3.0) as probe:
            r = await probe.get(f"{inference_url.rstrip('/')}/models")
        if r.status_code >= 500:
            raise RuntimeError(f"models endpoint returned {r.status_code}")
    except Exception as exc:
        logger.info("rewriter.identity_fallback", reason=str(exc))
        return IdentityRewriter(), "identity"

    client = VLLMChatClient(
        base_url=inference_url.rstrip("/"),
        api_key=settings.inference_api_key,
        model=settings.inference_model,
    )
    return LLMQueryRewriter(client=client), "llm"


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings: RetrievalSettings = get_settings()
    configure_logging(level=settings.log_level, fmt=settings.log_format)
    setup_telemetry(
        app,
        service_name=settings.service_name,
        otlp_endpoint=settings.otel_exporter_otlp_endpoint,
    )

    embedder = SentenceTransformersEmbedder(
        model_name=settings.embedding_model,
        device=settings.embedder_device,
        dim=settings.qdrant_vector_size,
    )
    reranker = BGEReranker(
        model_name=settings.reranker_model,
        device=settings.reranker_device,
    )
    qdrant = QdrantAdapter(
        url=settings.qdrant_url,
        collection=settings.qdrant_collection,
        api_key=settings.qdrant_api_key,
    )

    chunks = []
    if await qdrant.healthcheck():
        try:
            chunks = await qdrant.fetch_all_chunks()
        except Exception as exc:
            logger.warning("bm25.fetch_failed", error=str(exc))
    bm25 = BM25Index.from_chunks(chunks)

    rewriter, rewriter_label = await _maybe_build_rewriter(settings)

    pipeline = SearchPipeline(
        rewriter=rewriter,  # type: ignore[arg-type]
        embedder=embedder,
        bm25=bm25,
        qdrant=qdrant,
        reranker=reranker,
        rrf_k=settings.rrf_k,
    )

    app.state.embedder = embedder
    app.state.reranker = reranker
    app.state.qdrant = qdrant
    app.state.bm25 = bm25
    app.state.pipeline = pipeline
    app.state.rewriter_label = rewriter_label

    logger.info(
        "retrieval.startup",
        env=settings.env,
        qdrant_url=settings.qdrant_url,
        bm25_chunks=len(bm25),
        rewriter=rewriter_label,
    )
    try:
        yield
    finally:
        await qdrant.aclose()
        logger.info("retrieval.shutdown")


app = FastAPI(
    title="CinemaIQ Retrieval",
    description="Hybrid search (BM25 + dense) + rerank + LLM query rewriting.",
    version="0.1.0",
    lifespan=lifespan,
)
app.include_router(embed_router)
app.include_router(rerank_router)
app.include_router(search_router)


@app.get("/health", response_model=HealthResponse, tags=["meta"])
async def health() -> HealthResponse:
    return HealthResponse(status="ok", service="retrieval", version="0.1.0")


@app.get("/ready", response_model=ReadyResponse, tags=["meta"])
async def ready() -> ReadyResponse:
    qdrant: QdrantAdapter | None = getattr(app.state, "qdrant", None)
    bm25: BM25Index | None = getattr(app.state, "bm25", None)
    rewriter_label: str = getattr(app.state, "rewriter_label", "unknown")
    qdrant_ok = await qdrant.healthcheck() if qdrant else False
    return ReadyResponse(
        status="ready" if qdrant_ok else "degraded",
        service="retrieval",
        version="0.1.0",
        qdrant_reachable=qdrant_ok,
        bm25_chunks=len(bm25) if bm25 else 0,
        rewriter=rewriter_label,
    )


def run() -> None:
    import uvicorn

    s = get_settings()
    uvicorn.run(
        "cinemaiq.retrieval.main:app",
        host="0.0.0.0",  # noqa: S104
        port=s.retrieval_port,
        log_config=None,
    )
