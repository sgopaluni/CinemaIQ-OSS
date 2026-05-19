# Module 4 — MCP + Inference

Code locations: `services/mcp-server/`, `services/inference/`, `infra/terraform/inference-ec2-spot/`, `docs/architecture/03-inference.md`

## What was built

**MCP Server:** 4 movie-domain tools exposed over the Model Context Protocol stdio transport. Claude Desktop (and any other MCP host) can call these tools without custom integration.

**Inference layer:** A FastAPI wrapper at port 8004 that normalises auth and proxies to `vllm serve`, with a Bedrock fallback path. EC2 Spot Terraform module to run vLLM on a `g5.xlarge`.

## MCP: what it is and why it matters

Before MCP, plugging tools into an AI host was N×M: N tools × M hosts = N×M custom adapters. MCP standardizes the protocol so you write the tool server once, and any MCP-compatible host uses it.

An MCP server exposes three primitives: **tools** (callable functions), **resources** (readable data), **prompts** (reusable templates). CinemaIQ implements tools only.

**Transport: stdio** — the MCP host launches `cinemaiq-mcp-stdio` as a child process and communicates over stdin/stdout with JSON-RPC framing. No HTTP server needed for local use; SSE transport can be added for remote use.

**Claude Desktop integration:**
```json
{
  "mcpServers": {
    "cinemaiq": {
      "command": "cinemaiq-mcp-stdio",
      "env": { "RETRIEVAL_URL": "http://localhost:8001" }
    }
  }
}
```

## The 4 tools

| Tool | What it does | Key design |
|------|-------------|------------|
| `search_movies` | Semantic + keyword search, optional genre/year/rating/language filters | Passes filters through to retrieval's `POST /search` |
| `get_movie_details` | Metadata for a known `movie_id` | Queries retrieval with `section=metadata` filter |
| `get_reviews` | Review passages for a movie | Queries retrieval with `section=review` filter |
| `compare_films` | Side-by-side comparison of two movies | Calls `_get_movie_details` twice (could be parallelized with `asyncio.gather`) |

All 4 are thin HTTP clients to the retrieval service. The MCP server holds no state, no models, no indexes — it can scale independently and restart freely.

## Inference wrapper design

The wrapper (port 8004) exists for three reasons:

1. **Auth normalisation** — downstream services pass `local-dev` as the API key; the wrapper holds the real vLLM key and passes it upstream
2. **Future Bedrock fallback** — if vLLM is unreachable, route to `anthropic.claude-3-5-sonnet-20241022-v2:0` via Bedrock (planned, not currently wired)
3. **Metrics surface** — emit OTel spans per LLM call (input/output tokens, latency) without polluting agent code

## vLLM on EC2 Spot

**Why vLLM:** PagedAttention manages KV cache like OS virtual memory pages — multiple requests share GPU memory dynamically. Result: 5–20x throughput vs `transformers.generate()`. OpenAI-compatible API means zero client-side changes when switching from a hosted model.

**Why Spot:** g5.xlarge on-demand is ~$1/hr; Spot is ~$0.40–0.60/hr. vLLM is stateless (model weights on disk, no in-memory session state) so interruption is safe — the agent's `VLLMChatClient` retries 3× with exponential backoff.

**AMI:** AWS Deep Learning Base GPU AMI (Ubuntu 22.04, owner `898082745236`). Arrives with NVIDIA drivers, Docker, and the NVIDIA Container Toolkit pre-installed. No host PyTorch needed — vLLM runs in its own Docker container.

**Terraform key patterns:**

```hcl
# Dynamic AMI lookup — never hardcode an AMI ID
data "aws_ami" "dlami" {
  most_recent = true
  owners      = ["898082745236"]
  filter { name = "name"; values = ["Deep Learning Base OSS Nvidia Driver GPU AMI*"] }
}

# templatefile() renders the user-data bash script
user_data = base64encode(templatefile("user_data.sh.tpl", {
  model_id   = var.model_id
  vllm_image = var.vllm_image
  ...
}))

# precondition prevents open-world security groups
lifecycle {
  precondition {
    condition     = length(var.allowed_ingress_cidrs) > 0
    error_message = "Specify at least one CIDR — do not use 0.0.0.0/0."
  }
}
```

## Alternatives considered

See `docs/architecture/03-inference.md` for the full comparison table. Summary:

- **TGI** — near-identical feature set; vLLM chosen for earlier Gemma 4 support and slightly better PagedAttention throughput at low concurrency
- **TensorRT-LLM** — maximum throughput but requires compiling an engine per GPU type; incompatible with Spot instance diversity
- **NVIDIA NIM** — easiest ops but not fully open-source, no Gemma 4 support at project start
- **Bedrock** — zero ops; used as fallback; main drawbacks are latency and per-token cost at scale

## Failure modes encountered

| Failure | Cause | Fix |
|---------|-------|-----|
| Terraform AMI lookup returned nothing | AMI naming changed; filter for "PyTorch 2.4" matched zero results in 2026 | Changed filter to `"Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04)*"` |
| vLLM container not pulling | Transient EC2→DockerHub network flake on first boot | Retry loop (3 attempts with 10s sleep) in `user_data.sh.tpl` |
