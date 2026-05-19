# inference

Thin wrapper in front of the vLLM OpenAI-compatible server. Adds:

- Auth header normalization.
- Bedrock fallback when vLLM is unavailable or returns 5xx.
- Health/ready/metrics for Kubernetes probes and HPA.

Phase 1: skeleton + health endpoints. The proxy + fallback logic lands in Phase 4.

> vLLM itself runs in a sibling container (different image, GPU node) — this wrapper is CPU-only and routes requests to it.
