"""mcp-server settings."""

from __future__ import annotations

from functools import lru_cache

from pydantic import Field
from pydantic_settings import SettingsConfigDict

from cinemaiq.core import BaseAppSettings


class MCPServerSettings(BaseAppSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    service_name: str = "mcp-server"
    mcp_server_port: int = Field(default=8003, ge=1, le=65535)

    # TMDb (proxied via the search / details tools)
    tmdb_api_key: str | None = None
    tmdb_api_base_url: str = "https://api.themoviedb.org/3"
    tmdb_rate_limit_per_sec: float = 4.0

    # Retrieval service (the search_movies tool fans out here)
    retrieval_url: str = "http://retrieval:8001"


@lru_cache(maxsize=1)
def get_settings() -> MCPServerSettings:
    return MCPServerSettings()
