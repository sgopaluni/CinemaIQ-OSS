# vLLM as the default inference server

- Status: proposed
- Date: 2026-05-16
- Deciders: charan
- Tags: inference, gpu, serving

## Context and Problem Statement

CinemaIQ needs a self-hostable, OpenAI-compatible inference server for the local and reference deployments, with a managed fallback for resilience.

## Considered Options

- vLLM
- TGI (HuggingFace)
- Triton + TensorRT-LLM
- NVIDIA NIM
- Bedrock-only (managed)

## Decision Outcome

Chosen option: "vLLM with Bedrock fallback".

## Links

- [docs/architecture/03-inference.md](../architecture/03-inference.md)
