# EKS managed node groups (no Karpenter) in the 7-day scope

- Status: proposed
- Date: 2026-05-16
- Deciders: charan
- Tags: kubernetes, eks, autoscaling

## Context and Problem Statement

> TODO (Phase 7): Justify shipping managed node groups (one CPU, one GPU) in the 7-day build, with Karpenter as documented future work. Capture the tradeoffs vs Cluster Autoscaler and Karpenter, and the migration path.

## Decision Drivers

- 7-day scope: time-to-screenshot matters more than steady-state cost.
- GPU node provisioning needs to be predictable for the demo.
- Karpenter's value compounds with scale and bin-packing diversity, which the demo workload lacks.

## Considered Options

- Managed node groups (one CPU, one GPU)
- Cluster Autoscaler on managed node groups
- Karpenter

## Decision Outcome

Chosen option: "Managed node groups", because {TODO}.

## Links

- [docs/architecture/05-cloud-deployment.md](../architecture/05-cloud-deployment.md)
