# 04 — Evaluation

> TODO (Phase 7): RAGAS metrics, LLM-as-judge methodology, golden dataset design, CI gating thresholds.

This document will cover:

- RAGAS metrics in use: faithfulness, context precision, context recall, answer relevance — what each catches and what each misses.
- LLM-as-judge: pairwise comparison harness with Claude Sonnet as judge, including prompt-injection mitigation in the judge prompt.
- Golden dataset design: factual recall, multi-hop, ambiguous, out-of-scope, "I don't know" coverage; versioning policy.
- A/B methodology: baseline (no rerank) vs full RAG (hybrid + rerank + query rewrite) — how to read the delta.
- CI gating: thresholds in `.github/workflows/eval.yml` and how to handle regressions.
