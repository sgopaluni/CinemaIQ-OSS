"""Retrieval HTTP routes."""

from cinemaiq.retrieval.api.embed import router as embed_router
from cinemaiq.retrieval.api.rerank import router as rerank_router
from cinemaiq.retrieval.api.search import router as search_router

__all__ = ["embed_router", "rerank_router", "search_router"]
