"""retrieval service settings."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import SettingsConfigDict

from cinemaiq.core import BaseAppSettings


class RetrievalSettings(BaseAppSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    service_name: str = "retrieval"
    retrieval_port: int = Field(default=8001, ge=1, le=65535)

    # Qdrant
    qdrant_url: str = "http://qdrant:6333"
    qdrant_api_key: str | None = None
    qdrant_collection: str = "movies"
    qdrant_vector_size: int = 1024

    # Embedder
    embedding_model: str = "BAAI/bge-large-en-v1.5"
    embedder_device: Literal["cpu", "cuda", "mps"] = "cpu"

    # Reranker
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    reranker_device: Literal["cpu", "cuda", "mps"] = "cpu"
    reranker_top_k: int = 10

    # Hybrid fusion
    rrf_k: int = 60

    # Inference (query rewriter target — points at the wrapper, not vLLM directly)
    inference_url: str = "http://inference:8004/v1"
    inference_api_key: str = "local-dev"
    inference_model: str = "google/gemma-4-E4B-it"


@lru_cache(maxsize=1)
def get_settings() -> RetrievalSettings:
    return RetrievalSettings()
