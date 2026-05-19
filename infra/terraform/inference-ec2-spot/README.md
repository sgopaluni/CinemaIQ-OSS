# inference-ec2-spot

EC2 Spot launcher for vLLM serving Gemma 4 (OpenAI-compatible API on `:8000`).

This module exists because:

- vLLM requires CUDA → can't run on Apple Silicon.
- The wrapper service in `services/inference/` just proxies, so as long as
  there's an OpenAI-compat endpoint somewhere, the rest of CinemaIQ doesn't
  care where it lives.
- Phase 6 puts vLLM on EKS GPU nodes; Phase 2 needs something cheap and
  cycle-able, hence Spot.

## Cost

| Instance | GPU | VRAM | Spot ~$/hr (us-east-1) | Good for |
|---|---|---|---|---|
| **g5.xlarge** (default) | 1× A10G | 24GB | ~$0.30 – $0.45 | Gemma 4 E4B-it |
| g5.2xlarge | 1× A10G | 24GB | ~$0.40 – $0.55 | Gemma 4 9B (tight) |
| g6.xlarge | 1× L4 | 24GB | ~$0.30 – $0.50 | Same workloads, newer hw |

Phase 2 budget: a couple of hours of g5.xlarge spot ≈ $1.

## Prereqs

1. AWS CLI configured: `aws sts get-caller-identity` works.
2. (Optional) **HuggingFace token** — only needed if you switch `model_id` to a gated repo. The default `google/gemma-4-E4B-it` is ungated and works without one.
3. Your public IP for the SG ingress rule. Quick way: `curl -s ifconfig.me`.
4. Terraform ≥ 1.6.

## Quickstart

```bash
cd infra/terraform/inference-ec2-spot
cp terraform.tfvars.example terraform.tfvars
$EDITOR terraform.tfvars   # set allowed_ingress_cidrs (hf_token is optional)

terraform init
terraform apply -auto-approve

# Wait ~3-5 min for the instance + model download. Watch progress:
INSTANCE=$(terraform output -raw instance_id)
aws ssm start-session --target "$INSTANCE"   # then: docker logs -f vllm

# Once ready, point local CinemaIQ at it:
export INFERENCE_URL="$(terraform output -raw openai_base_url)"
export VLLM_API_KEY="local-dev"
```

Or use the make targets:

```bash
make inference-spot-up     # terraform apply, print URL
make inference-spot-down   # terraform destroy
```

## What's created

- 1× spot EC2 instance on a Deep Learning AMI (Ubuntu 22.04, drivers + Docker + nvidia-container-toolkit pre-installed).
- Security group: ingress on :8000 (and :22 if `key_pair_name` set) restricted to `allowed_ingress_cidrs`. Egress open for `docker pull` + HF model download.
- IAM role + instance profile with **SSM** and **CloudWatch Logs**. No SSH keys required; debug via `aws ssm start-session`.
- vLLM stdout shipped to CloudWatch log group `/cinemaiq/vllm` (one stream per instance).

## How CinemaIQ talks to it

Architecture:

```
laptop docker-compose:                         AWS:
  ┌──────────────────┐                         ┌──────────────────┐
  │ retrieval        │── HTTP POST /v1 ───────▶│ inference (EC2)  │
  │ agents           │                         │ vllm serve       │
  │ (eval scripts)   │                         │ port 8000        │
  └──────────────────┘                         └──────────────────┘
           │
           └── via INFERENCE_URL or services/inference/ proxy
```

The CinemaIQ inference wrapper (`services/inference`) can sit in front of
the EC2 endpoint to add auth normalization and Bedrock fallback. In Phase 2
the simplest path is to set `INFERENCE_URL` directly on the retrieval
service to the EC2 public URL.

## Tear-down

```bash
terraform destroy -auto-approve
```

EC2 Spot is gone; the Terraform state goes empty. The CloudWatch log group
persists by design (it has retention) — delete manually if you want it gone:

```bash
aws logs delete-log-group --log-group-name /cinemaiq/vllm --region us-east-1
```

## Security notes

- **Lock `allowed_ingress_cidrs` to your own IP.** The vLLM API key is not a
  strong auth boundary. Treat it like a basic shared secret only.
- **Don't put real PII through this.** Gemma is a base model — no Bedrock-style
  prompt-injection mitigation. Phase 6 production hardening covers that.
- **The HF token is on the instance.** It's passed via user-data and lives
  in instance metadata. Use a token scoped to read-only on Gemma repos only.
