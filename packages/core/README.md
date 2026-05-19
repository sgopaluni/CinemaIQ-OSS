# cinemaiq-core

Shared primitives every CinemaIQ service depends on:

- `cinemaiq.core.config.BaseAppSettings` — Pydantic Settings base with env loading.
- `cinemaiq.core.logging` — structlog setup (pretty in dev, JSON in prod).
- `cinemaiq.core.types` — common Pydantic v2 models crossing service boundaries.

This package has no runtime side-effects on import.
