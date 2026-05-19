"""CinemaIQ shared core primitives.

Exports the base settings class, logging setup, and common types used across
every service. No runtime side effects on import.
"""

from cinemaiq.core.config import BaseAppSettings
from cinemaiq.core.logging import configure_logging, get_logger
from cinemaiq.core.types import Citation, Movie, MovieChunk, RetrievalHit

__all__ = [
    "BaseAppSettings",
    "Citation",
    "Movie",
    "MovieChunk",
    "RetrievalHit",
    "configure_logging",
    "get_logger",
]
