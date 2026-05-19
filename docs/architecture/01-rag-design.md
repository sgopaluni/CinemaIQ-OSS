# 01 — RAG design

> TODO (Phase 7): hybrid retrieval architecture, embedding model selection, reranker tradeoffs, query rewriting strategy, metadata-filter taxonomy, and chunk-size experiments.

This document will cover:

- Hybrid retrieval (BM25 + dense) fusion strategy and weighting.
- Embedding model selection (bge-large-en-v1.5 vs Titan v2) with measured tradeoffs.
- Reranker integration (bge-reranker-v2-m3) and top-k tuning.
- Query rewriting via Bedrock Claude — when it helps, when it hurts.
- Metadata-filter taxonomy: year, genre, director, language.
- Chunk-size experiments and the final segmentation strategy.
- Mermaid diagram of the retrieval pipeline.
