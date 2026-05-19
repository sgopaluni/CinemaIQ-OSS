# Module 2 — Hybrid RAG

Code locations: `services/retrieval/`, `packages/llm-clients/`, `evals/`

## What was built

A retrieval service that answers `POST /search` with ranked, reranked passages:

1. **Query rewriting** — LLM expands the query for better recall (falls back to identity if inference is unreachable)
2. **Dual retrieval** — BM25 keyword search + Qdrant dense vector search run in parallel
3. **RRF fusion** — Reciprocal Rank Fusion combines the two ranked lists
4. **Cross-encoder reranking** — BGE-reranker-v2-m3 scores the top-30 candidates jointly with the query
5. **Metadata filtering** — server-side Qdrant filters applied before vector search (genre, year, director, rating, language)

Plus 10 hand-crafted Q&A pairs in `evals/golden/golden-v1.jsonl` and custom RAGAS-style faithfulness + answer relevance metrics.

## Key decisions and why

### Hybrid search over pure dense

Dense embeddings (bge-large-en-v1.5) excel at semantic matching. BM25 excels at exact-keyword matching. For movie queries:
- "Christopher Nolan" → BM25 wins (exact director name)
- "crime drama set in Sicily" → dense wins (semantic)

Running both and fusing with RRF costs nothing extra at query time (both are fast) and captures both failure modes.

### RRF over score normalization

BM25 scores are unbounded (0–∞). Qdrant cosine scores are [0, 1]. Adding them directly would let BM25 dominate. Normalizing scores requires calibration data. RRF uses only the rank position:

```
score(doc) = Σ 1 / (k + rank)   for each ranked list
```

k=60 was the value from the original RRF paper (Cormack et al., 2009) and remains the standard default.

### Two-stage retrieval: bi-encoder then cross-encoder

- **Bi-encoder:** Query and document embedded separately, cosine similarity. O(1) per query against a pre-built index. Fast — returns top-30 in milliseconds.
- **Cross-encoder:** Query and document attended jointly, single relevance score. O(n) — must process each pair. Slow — but only applied to top-30.

Result: cross-encoder precision at bi-encoder speed for the full corpus.

### LLM query rewriter with graceful degradation

On startup, retrieval probes `inference:8004/v1/models` with a 3-second timeout:
- Reachable → `LLMQueryRewriter` (calls inference for query expansion)
- Unreachable → `IdentityRewriter` (returns query unchanged, logs a warning)

This pattern means the retrieval service always starts and always serves requests, regardless of whether the inference service is up. No config flag, no circuit breaker library needed.

### HF model cache as a named Docker volume

BGE-large-en-v1.5 (~1.3 GB) and BGE-reranker-v2-m3 (~1.1 GB) download on first run. Without a volume, every `docker compose up --build` re-downloads them.

```yaml
services:
  retrieval:
    volumes:
      - hf_cache:/home/cinemaiq/.cache
volumes:
  hf_cache:  # survives container restarts and rebuilds
```

The retrieval Dockerfile uses `--create-home` in `useradd` and sets `ENV HF_HOME` to point inside that home dir.

## Failure modes encountered

| Failure | Cause | Fix |
|---------|-------|-----|
| `PermissionError` writing to `/home/cinemaiq` | `useradd` without `--create-home` left no home dir | `useradd --create-home --home-dir /home/cinemaiq` + ENV HF_HOME |
| Qdrant client/server mismatch | `qdrant-client==1.18` vs Qdrant server 1.10 | `check_compatibility=False` in `AsyncQdrantClient` |

## Custom RAGAS metrics (no ragas library dependency)

The `ragas` library requires LangChain callbacks and pulls a large dependency tree. We implemented the same two metrics from scratch against any OpenAI-compatible endpoint:

**Faithfulness:** extract all factual claims from the answer → for each, ask LLM if it's supported by the retrieved passages → score = supported / total.

**Answer relevance:** generate 3 questions from the answer → embed them + the original question → score = average cosine similarity.
