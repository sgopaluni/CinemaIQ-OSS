#!/usr/bin/env bash
# Minimal local smoke test — starts only Qdrant + retrieval, asks a few questions.
# No LLM, no Ollama, no Langfuse, no agents. ~2 GB RAM total.
#
# Usage:
#   ./scripts/test-local.sh                  # interactive: prompts for a question
#   ./scripts/test-local.sh "your question"  # one-shot query
#   ./scripts/test-local.sh --stop           # stop services and exit

set -euo pipefail

# Resolve repo root relative to this script so it works from any directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

# Bootstrap .env from example if it doesn't exist
if [[ ! -f ".env" ]]; then
  cp .env.example .env
fi

COMPOSE="docker compose -f infra/docker/docker-compose.yml"
RETRIEVAL="http://localhost:8001"
QUERY="${1:-}"

# ── helpers ──────────────────────────────────────────────────────────────────

green()  { printf '\033[32m%s\033[0m\n' "$*"; }
yellow() { printf '\033[33m%s\033[0m\n' "$*"; }
bold()   { printf '\033[1m%s\033[0m\n' "$*"; }
dim()    { printf '\033[2m%s\033[0m\n' "$*"; }

# ── stop flag ────────────────────────────────────────────────────────────────

if [[ "${QUERY}" == "--stop" ]]; then
  yellow "Stopping minimal stack..."
  $COMPOSE stop qdrant retrieval
  green "Done."
  exit 0
fi

# ── start minimal stack ──────────────────────────────────────────────────────

bold "=== CinemaIQ Minimal Test ==="
echo ""
yellow "Starting Qdrant + retrieval (no LLM, no agents, ~2 GB RAM)..."
$COMPOSE up -d qdrant retrieval

# Wait for retrieval to be ready (loads BGE embedder on first start ~30-60s)
echo -n "Waiting for retrieval service"
for i in $(seq 1 60); do
  STATUS=$(curl -sf "${RETRIEVAL}/ready" 2>/dev/null | python3 -c "import sys,json; d=json.load(sys.stdin); print(d.get('status',''))" 2>/dev/null || echo "")
  if [[ "${STATUS}" == "ready" ]]; then
    echo ""
    green "Retrieval ready."
    break
  fi
  echo -n "."
  sleep 3
done

# Confirm BM25 has data
CHUNKS=$(curl -sf "${RETRIEVAL}/ready" 2>/dev/null | python3 -c "import sys,json; print(json.load(sys.stdin).get('bm25_chunks',0))" 2>/dev/null || echo 0)
if [[ "${CHUNKS}" -eq 0 ]]; then
  yellow "No chunks in BM25 index — data may not be ingested yet."
  yellow "Run:  docker compose --profile ingest -f infra/docker/docker-compose.yml run --rm data"
  exit 1
fi
dim "  ${CHUNKS} chunks indexed"
echo ""

# ── warm up the embedding model ───────────────────────────────────────────────
# /ready returns OK as soon as the service starts, but the BGE model loads
# lazily on the first actual search. Warm it now so user queries are instant.

echo -n "Warming up embedding model (first run loads ~1.3 GB, takes ~60s)"
for i in $(seq 1 40); do
  WARM=$(curl -sf --max-time 5 "${RETRIEVAL}/search" \
    -H "Content-Type: application/json" \
    -d '{"query":"warmup","top_k":1,"rewrite_query":false,"rerank":false}' \
    2>/dev/null || echo "")
  if [[ -n "${WARM}" ]]; then
    echo ""
    green "Model ready."
    break
  fi
  echo -n "."
  sleep 3
done
echo ""

# ── search function ───────────────────────────────────────────────────────────

search() {
  local query="$1"
  local top_k="${2:-5}"

  bold "Q: ${query}"
  echo ""

  # Build JSON payload safely via python to handle quotes/special chars in query
  PAYLOAD=$(python3 -c "
import json, sys
print(json.dumps({
  'query': sys.argv[1],
  'top_k': int(sys.argv[2]),
  'rewrite_query': False,
  'rerank': False
}))
" "${query}" "${top_k}")

  RESULT=$(curl -s --max-time 120 "${RETRIEVAL}/search" \
    -H "Content-Type: application/json" \
    -d "${PAYLOAD}" 2>/dev/null || true)

  CINEMAIQ_RESULT="${RESULT}" python3 - "${query}" << 'PYEOF'
import sys, json, os

raw = os.environ.get("CINEMAIQ_RESULT", "").strip()
query_label = sys.argv[1]

if not raw:
    print("  No response from retrieval service — model may still be loading, try again in 30s.")
    sys.exit(0)

try:
    data = json.loads(raw)
except json.JSONDecodeError:
    print(f"  Unexpected response: {raw[:200]}")
    sys.exit(0)

if "detail" in data:
    print(f"  Service error: {data['detail']}")
    sys.exit(0)

hits = data.get("hits", [])
diag = data.get("diagnostics", {})

if not hits:
    print("  No results found for this query.")
else:
    for i, h in enumerate(hits, 1):
        chunk = h["chunk"]
        score = h.get("rerank_score") or h.get("score", 0)
        movie = chunk["movie_id"]
        text  = chunk["text"][:120]
        print(f"  [{i}] {movie}  (score={score:.4f})")
        print(f"      {text}")
        print()

total_ms = diag.get("total_ms", 0)
print(f"\033[2m  Retrieved in {total_ms/1000:.1f}s  |  bm25={diag.get('bm25_n',0)}  dense={diag.get('dense_n',0)}  fused={diag.get('fused_n',0)}\033[0m")
PYEOF

  echo ""
}

# ── run queries ───────────────────────────────────────────────────────────────

if [[ -n "${QUERY}" ]]; then
  # Single query from argument
  search "${QUERY}"
else
  # Demo: run a few built-in questions
  yellow "Running sample queries (reranker off for speed)..."
  echo ""

  search "Christopher Nolan thriller films"
  search "best crime drama with high ratings"
  search "sci-fi movies with Matthew McConaughey"
  search "animated family movies"

  echo "────────────────────────────────────────────"
  bold "Ask your own question:"
  echo ""
  read -rp "  Query: " USER_QUERY
  if [[ -n "${USER_QUERY}" ]]; then
    echo ""
    search "${USER_QUERY}"
  fi
fi

echo ""
dim "Stack still running. To stop:  ./scripts/test-local.sh --stop"
