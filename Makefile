.DEFAULT_GOAL := help
SHELL := /usr/bin/env bash

# ---- env ---------------------------------------------------------------------
UV       ?= uv
COMPOSE  ?= docker compose -f infra/docker/docker-compose.yml
PY       ?= $(UV) run python
PYTEST   ?= $(UV) run pytest
RUFF     ?= $(UV) run ruff
MYPY     ?= $(UV) run mypy

# ---- meta --------------------------------------------------------------------
.PHONY: help
help: ## Show this help
	@awk 'BEGIN {FS = ":.*##"; printf "Usage: make <target>\n\nTargets:\n"} \
		/^[a-zA-Z_-]+:.*?##/ { printf "  \033[36m%-20s\033[0m %s\n", $$1, $$2 }' \
		$(MAKEFILE_LIST)

# ---- workspace ---------------------------------------------------------------
.PHONY: install
install: ## Sync the uv workspace (creates .venv, installs all members)
	$(UV) sync --all-packages

.PHONY: dev
dev: ## Run the api-gateway locally with reload
	$(UV) run --package cinemaiq-api-gateway uvicorn cinemaiq.api_gateway.main:app --reload --host 0.0.0.0 --port 8000

# ---- quality -----------------------------------------------------------------
.PHONY: lint
lint: ## Ruff + mypy across the workspace
	$(RUFF) check .
	$(RUFF) format --check .
	$(MYPY) packages services data

.PHONY: format
format: ## Apply ruff format + autofix
	$(RUFF) format .
	$(RUFF) check --fix .

.PHONY: test
test: ## Run pytest (unit + integration)
	$(PYTEST) -ra

.PHONY: test-unit
test-unit: ## Run unit tests only
	$(PYTEST) -ra -m unit

.PHONY: test-integration
test-integration: ## Run integration tests only (requires docker-up)
	$(PYTEST) -ra -m integration

# ---- evaluation --------------------------------------------------------------
.PHONY: eval
eval: ## Run the mini-eval (retrieval-only metrics; add INFERENCE_URL for LLM judge)
	$(PY) -m cinemaiq.evals run \
	  --golden evals/golden/golden-v1.jsonl \
	  --out evals/reports/mini-eval-latest.md \
	  --retrieval-url $${RETRIEVAL_URL:-http://localhost:8001}

.PHONY: eval-with-llm
eval-with-llm: ## Run the mini-eval with RAGAS faithfulness + answer relevance (needs vLLM)
	$(PY) -m cinemaiq.evals run \
	  --golden evals/golden/golden-v1.jsonl \
	  --out evals/reports/mini-eval-llm-latest.md \
	  --retrieval-url $${RETRIEVAL_URL:-http://localhost:8001} \
	  --with-llm \
	  --inference-url $${INFERENCE_URL:?set INFERENCE_URL to your EC2 vLLM endpoint}

# ---- local stack -------------------------------------------------------------
.PHONY: docker-up
docker-up: ## Bring up local stack: qdrant, langfuse (+ postgres), services
	$(COMPOSE) up -d --build

.PHONY: docker-down
docker-down: ## Tear down local stack
	$(COMPOSE) down -v

.PHONY: docker-logs
docker-logs: ## Tail logs from local stack
	$(COMPOSE) logs -f --tail=100

# ---- data --------------------------------------------------------------------
.PHONY: ingest-samples
ingest-samples: ## Ingest the 50-movie sample dataset into local Qdrant
	$(PY) -m cinemaiq.data ingest --source samples --limit 50

# ---- inference: EC2 Spot vLLM (Phase 2) --------------------------------------
.PHONY: inference-spot-up
inference-spot-up: ## Launch EC2 Spot vLLM (Gemma 4) and wait for /v1/models ready
	bash infra/scripts/inference-spot-up.sh

.PHONY: inference-spot-down
inference-spot-down: ## Destroy the EC2 Spot vLLM box
	bash infra/scripts/inference-spot-down.sh

# ---- cloud (Phase 6) ---------------------------------------------------------
.PHONY: deploy-dev
deploy-dev: ## Deploy umbrella Helm chart to the dev EKS cluster
	bash infra/scripts/bootstrap-eks.sh

.PHONY: tear-down
tear-down: ## Destroy all billable AWS resources from the dev stack
	bash infra/scripts/tear-down.sh
