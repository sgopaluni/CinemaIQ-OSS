"""structlog configuration.

`configure_logging` is idempotent and safe to call from service startup.
Pretty renderer in dev, JSON in prod.
"""

from __future__ import annotations

import logging
import sys
from typing import Any, cast

import structlog


def configure_logging(*, level: str = "INFO", fmt: str = "pretty") -> None:
    """Configure structlog and the stdlib logger to share a JSON or pretty pipeline."""
    log_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(format="%(message)s", stream=sys.stdout, level=log_level)

    shared_processors: list[Any] = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
    ]

    renderer: Any
    renderer = (
        structlog.dev.ConsoleRenderer(colors=True)
        if fmt == "pretty"
        else structlog.processors.JSONRenderer()
    )

    structlog.configure(
        processors=[*shared_processors, renderer],
        wrapper_class=structlog.make_filtering_bound_logger(log_level),
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str | None = None) -> structlog.stdlib.BoundLogger:
    """Return a structlog logger; configure_logging() must have run first."""
    return cast(
        structlog.stdlib.BoundLogger, structlog.get_logger(name) if name else structlog.get_logger()
    )
