# Inference Layer: vLLM on EC2 Spot

## Overview

CinemaIQ uses **vLLM** as its primary LLM inference server, running `google/gemma-4-E4B-it` on an AWS EC2 `g5.xlarge` Spot instance. A thin FastAPI wrapper at port 8004 sits between the agents/retrieval services and the raw vLLM process, providing auth normalisation and a future Bedrock fallback path.

```
┌───────────────┐     HTTP/OpenAI     ┌─────────────────┐     HTTP/OpenAI     ┌──────────────┐
│ agents:8002   │ ──────────────────► │ inference:8004  │ ──────────────────► │ vLLM :8000   │
│ retrieval:8001│                     │  (FastAPI proxy) │                     │ gemma-4-E4B  │
└───────────────┘                     └─────────────────┘                     └──────────────┘
                                              │
                                              │  (future fallback)
                                              ▼
                                      ┌──────────────────┐
                                      │  Amazon Bedrock  │
                                      │  claude-3.5-sonnet│
                                      └──────────────────┘
```

## Why vLLM?

| Criterion | vLLM | TGI (HuggingFace) | Triton + TensorRT | NVIDIA NIM |
|-----------|------|-------------------|-------------------|------------|
| **OpenAI-compatible API** | Native | Yes (via adapter) | No (custom proto) | Yes |
| **Continuous batching** | PagedAttention | Yes | Manual | Yes |
| **Quantisation** | AWQ, GPTQ, FP8 | GPTQ, AWQ | INT8, FP16 | INT8, FP8 |
| **Cold start** | ~60s model load | ~90s | ~120s (engine build) | ~30s (cached) |
| **Spot-safe restart** | Yes (stateless) | Yes | No (engine rebuild) | Yes |
| **OSS / self-hostable** | Yes (Apache-2) | Yes (Apache-2) | Yes (BSD) | No (NVIDIA licence) |
| **Gemma 4 support** | Yes (gemma4 tag) | Yes | Requires manual config | No |
| **Dev complexity** | Low | Low | High | Medium |

**Decision:** vLLM wins on simplicity + Gemma 4 native support + best PagedAttention throughput for our workload (short prompts, 512-token outputs, <5 concurrent users in dev).

## Model: google/gemma-4-E4B-it

- **Parameters:** 4B instruction-tuned
- **Context window:** 8 192 tokens (we cap `max_model_len=4096` to save VRAM)
- **VRAM:** ~8 GB at BF16 → fits a g5.xlarge (24 GB A10G) with headroom for KV cache
- **Licence:** Gemma Terms of Use (open weights, ungated — no HF token required)
- **Image:** `ghcr.io/vllm-project/vllm-openai:gemma4` (ships CUDA 12.9, cuDNN, Flash Attention 2)

## EC2 Spot Configuration

```hcl
instance_type = "g5.xlarge"   # 1× A10G (24 GB), 4 vCPU, 16 GB RAM
spot_price    = "0.60"        # on-demand ~$1.006/hr; 0.60 gives ~40 % saving
```

Spot interruptions are handled by:
1. `--restart unless-stopped` on the Docker container — survives soft reboots
2. vLLM is **stateless** — no persistent state beyond model weights (cached on ephemeral NVMe)
3. Agents and retrieval services retry LLM calls (3× with exponential backoff via `VLLMChatClient`)

## vLLM Launch Flags (user_data.sh.tpl)

```bash
vllm serve google/gemma-4-E4B-it \
  --api-key "${vllm_api_key}" \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.85 \
  --host 0.0.0.0 \
  --port 8000
```

- `--gpu-memory-utilization 0.85`: leaves 15 % GPU RAM for OS + NVIDIA kernel
- `--max-model-len 4096`: halves KV cache footprint vs full 8 192 context; adequate for RAG prompts (retrieved passages + query ≈ 1 500 tokens)

## Inference Wrapper (services/inference)

The wrapper exists to:
1. **Normalise auth** — downstream services pass a single `local-dev` key; the wrapper holds the real vLLM key
2. **Future Bedrock fallback** — if vLLM is unreachable, the wrapper can reroute to `anthropic.claude-3-5-sonnet-20241022-v2:0` via AWS Bedrock (not wired in Phase 3, ready in Phase 6)
3. **Metrics surface** — OpenTelemetry spans per LLM call without polluting agent code

## Alternatives Considered

### TGI (Text Generation Inference)
Strong choice; nearly identical feature set to vLLM. We chose vLLM because its `gemma4`-tagged image was available before TGI's, and PagedAttention has slightly better throughput for our low-concurrency workload.

### Triton Inference Server + TensorRT-LLM
Maximum throughput at scale but requires compiling a TensorRT engine per GPU type — incompatible with Spot diversity. Adds 30+ minutes to the build pipeline. Appropriate for a production fleet with fixed GPU SKUs.

### NVIDIA NIM
Easiest to operate but requires an NGC API key, is not fully open-source, and lacked Gemma 4 support at project start. Good option if the team moves to NVIDIA-managed infrastructure.

### Amazon Bedrock (fully managed)
Zero ops cost; used as fallback. Main drawbacks: latency (100–300 ms cold), per-token pricing at scale, and no control over model version or quantisation.

## HPA on vllm_requests_running (Phase 6)

In the EKS deployment, the Horizontal Pod Autoscaler targets the Prometheus custom metric
`vllm:num_requests_running` (exposed by vLLM's `/metrics` endpoint). Scale-out triggers at
≥ 4 in-flight requests; scale-in at ≤ 1. This metric is a leading indicator of GPU saturation
and avoids the lag introduced by CPU/memory metrics.

## Observability

Every LLM call from `VLLMChatClient` emits:
- `llm.input_tokens` / `llm.output_tokens` counters (via OTel)
- `llm.latency_ms` histogram
- `correlation_id` attribute (tied to the LangGraph run)

Traces are collected by the OpenTelemetry Collector and exported to Langfuse for session-level replay.
