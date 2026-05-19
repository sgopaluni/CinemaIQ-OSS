"""Pydantic Settings base used by every CinemaIQ service.

Services subclass `BaseAppSettings` to add their own fields. Loading order
follows pydantic-settings defaults: env vars > .env file > class defaults.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

Env = Literal["dev", "staging", "prod"]
LogFormat = Literal["pretty", "json"]


class BaseAppSettings(BaseSettings):
    """Base settings shared by every service.

    Subclass and add service-specific fields. Each service sets `service_name`
    so logs and traces are attributable.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    env: Env = Field(default="dev", description="Deployment environment.")
    service_name: str = Field(
        default="cinemaiq",
        description="Service identifier used in logs, metrics, and traces.",
    )
    log_level: str = Field(default="INFO")
    log_format: LogFormat = Field(default="pretty")
    otel_exporter_otlp_endpoint: str | None = Field(default=None)
