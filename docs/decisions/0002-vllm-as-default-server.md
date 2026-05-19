# vLLM as the default inference server

- Status: proposed
- Date: 2026-05-16
- Deciders: charan
- Tags: inference, gpu, serving

## Context and Problem Statement

> TODO (Phase 7): Compare vLLM against TGI, Triton + TensorRT-LLM, and NIM. Justify vLLM as the default for the reference architecture while keeping Bedrock as the managed fallback.

## Decision Drivers

- TODO

## Considered Options

- vLLM
- TGI (HuggingFace)
- Triton + TensorRT-LLM
- NVIDIA NIM
- Bedrock-only (managed)

## Decision Outcome

Chosen option: "vLLM with Bedrock fallback", because {TODO}.

## Links

- [docs/architecture/03-inference.md](../architecture/03-inference.md)
