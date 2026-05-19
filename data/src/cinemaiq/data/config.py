"""Data-package settings (Qdrant target, TMDb key, embedder backend)."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic_settings import SettingsConfigDict

from cinemaiq.core import BaseAppSettings


class DataSettings(BaseAppSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    service_name: str = "data"

    # Qdrant
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    qdrant_collection: str = "movies"
    qdrant_vector_size: int = 1024

    # TMDb
    tmdb_api_key: str | None = None
    tmdb_api_base_url: str = "https://api.themoviedb.org/3"
    tmdb_rate_limit_per_sec: float = 4.0

    # Embedder
    embedding_backend: Literal["local", "remote", "sentence-transformers", "bedrock"] = "local"
    embedding_model: str = "BAAI/bge-large-en-v1.5"
    retrieval_url: str = "http://localhost:8001"


@lru_cache(maxsize=1)
def get_settings() -> DataSettings:
    return DataSettings()
