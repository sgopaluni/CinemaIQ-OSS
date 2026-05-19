"""inference wrapper settings."""

from __future__ import annotations

from functools import lru_cache

from pydantic import Field
from pydantic_settings import SettingsConfigDict

from cinemaiq.core import BaseAppSettings


class InferenceSettings(BaseAppSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    service_name: str = "inference"
    inference_port: int = Field(default=8004, ge=1, le=65535)

    # Upstream vLLM (OpenAI-compatible)
    vllm_base_url: str = "http://vllm:8000/v1"
    vllm_model: str = "google/gemma-4-E4B-it"
    vllm_api_key: str = "local-dev"
    vllm_max_tokens: int = 2048

    # Bedrock fallback
    aws_region: str = "us-east-1"
    bedrock_model_id: str = "anthropic.claude-3-5-sonnet-20241022-v2:0"


@lru_cache(maxsize=1)
def get_settings() -> InferenceSettings:
    return InferenceSettings()
