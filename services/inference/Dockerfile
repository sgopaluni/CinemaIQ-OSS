# syntax=docker/dockerfile:1.7
# Wrapper image only (CPU). The actual vLLM server runs from vllm/vllm-openai
# on GPU nodes — see infra/docker/docker-compose.yml and infra/helm/inference/.
FROM python:3.11-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv

RUN pip install --no-cache-dir uv==0.4.18

WORKDIR /repo
COPY pyproject.toml uv.lock* ./
COPY packages/core ./packages/core
COPY packages/llm-clients ./packages/llm-clients
COPY packages/observability ./packages/observability
COPY services/inference ./services/inference

RUN uv sync --frozen --package cinemaiq-inference --no-dev --no-editable || \
    uv sync --package cinemaiq-inference --no-dev --no-editable

FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH"

RUN groupadd --system --gid 1001 cinemaiq \
    && useradd --system --uid 1001 --gid cinemaiq cinemaiq

COPY --from=builder /opt/venv /opt/venv

WORKDIR /app
USER cinemaiq

EXPOSE 8004

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request, sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8004/health').status == 200 else 1)"

CMD ["python", "-m", "uvicorn", "cinemaiq.inference.main:app", "--host", "0.0.0.0", "--port", "8004"]
