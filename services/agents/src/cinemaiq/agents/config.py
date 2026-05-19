"""agents service settings."""

from __future__ import annotations

from functools import lru_cache

from pydantic import Field
from pydantic_settings import SettingsConfigDict

from cinemaiq.core import BaseAppSettings


class AgentsSettings(BaseAppSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    service_name: str = "agents"
    agents_port: int = Field(default=8002, ge=1, le=65535)

    # Upstream services
    retrieval_url: str = "http://retrieval:8001"
    mcp_server_url: str = "http://mcp-server:8003"
    inference_url: str = "http://inference:8004/v1"

    # LangGraph
    langgraph_checkpoint_db: str = "sqlite:///./agents-checkpoint.db"
    supervisor_max_turns: int = Field(default=8, ge=1, le=32)

    # Inference (vLLM wrapper)
    inference_api_key: str = "local-dev"
    inference_model: str = "google/gemma-4-E4B-it"

    # LLM backend (Bedrock fallback — unused in Phase 3 but kept for Phase 6)
    aws_region: str = "us-east-1"
    bedrock_model_id: str = "anthropic.claude-3-5-sonnet-20241022-v2:0"

    # Langfuse
    langfuse_host: str = "http://langfuse:3000"
    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None


@lru_cache(maxsize=1)
def get_settings() -> AgentsSettings:
    return AgentsSettings()
