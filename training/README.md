# Training (future work)

Fine-tuning is **explicitly out of scope for the 7-day build**. This directory ships in Phase 7 as a stub describing the planned approach. No training job runs in the demo.

## Planned approach

SFT with LoRA against an open-weight base model (default: `Qwen/Qwen2.5-7B-Instruct`), driven from SageMaker. Use cases the SFT pass would target:

- Closer adherence to the CinemaIQ answer schema (citations, "I don't know" behavior).
- Better tone control for the Critic agent.
- Marginal-cost retrieval-grounded generation latency reduction by tightening the model's reliance on retrieved passages.

## Why LoRA

- ~1% trainable params → fits on a single A10G or A100 40GB.
- Multiple adapters can be swapped at serving time without redeploying the base.
- Eval delta is comparable to full SFT on the small-corpus regime CinemaIQ lives in.

## Why SageMaker

- Already in the SA toolbelt; provides spot training and managed lifecycle.
- IAM-native; pairs cleanly with the EKS IRSA roles in `infra/terraform/dev/`.

## Files in this directory

- [`sft-lora/config.example.yaml`](./sft-lora/config.example.yaml) — example LoRA + Trainer config.
- [`sagemaker/estimator.example.py`](./sagemaker/estimator.example.py) — example SageMaker `HuggingFace` estimator wiring.

## Open questions for the real SFT pass

- Synthetic vs human-curated training set? (Likely synthetic distilled from Bedrock Claude with human review of a 10% sample.)
- Whether to do DPO / KTO after SFT for the Critic. RLHF-lite would likely matter more here than for the Researcher.
- Eval gating: which RAGAS / LLM-judge thresholds the adapter must beat before promotion.
