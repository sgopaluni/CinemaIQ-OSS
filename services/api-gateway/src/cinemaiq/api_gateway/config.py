"""api-gateway settings."""

from __future__ import annotations

from functools import lru_cache

from pydantic import Field
from pydantic_settings import SettingsConfigDict

from cinemaiq.core import BaseAppSettings


class GatewaySettings(BaseAppSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="",
        extra="ignore",
    )

    service_name: str = "api-gateway"
    api_gateway_port: int = Field(default=8000, ge=1, le=65535)

    # Downstream service URLs (resolved inside docker-compose; overridden in Helm values).
    retrieval_url: str = "http://retrieval:8001"
    agents_url: str = "http://agents:8002"
    inference_url: str = "http://inference:8004/v1"

    # Auth — disabled in dev; replace before prod.
    api_gateway_auth_disabled: bool = True
    api_gateway_jwt_audience: str = "cinemaiq"
    api_gateway_jwt_issuer: str | None = None


@lru_cache(maxsize=1)
def get_settings() -> GatewaySettings:
    return GatewaySettings()
