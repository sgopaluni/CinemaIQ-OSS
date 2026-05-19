"""External adapters: embedder, reranker, Qdrant, vLLM."""

from cinemaiq.retrieval.adapters.embedder import SentenceTransformersEmbedder
from cinemaiq.retrieval.adapters.qdrant_client import QdrantAdapter
from cinemaiq.retrieval.adapters.reranker import BGEReranker

__all__ = ["BGEReranker", "QdrantAdapter", "SentenceTransformersEmbedder"]
