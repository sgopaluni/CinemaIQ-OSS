# syntax=docker/dockerfile:1.7
FROM python:3.11-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv

RUN pip install --no-cache-dir uv==0.4.18

WORKDIR /repo
COPY pyproject.toml uv.lock* ./
COPY packages/core ./packages/core
COPY data ./data

RUN uv sync --frozen --package cinemaiq-data --no-dev --no-editable || \
    uv sync --package cinemaiq-data --no-dev --no-editable

FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH"

COPY --from=builder /opt/venv /opt/venv

CMD ["cinemaiq-data", "ingest", "--source", "samples"]
