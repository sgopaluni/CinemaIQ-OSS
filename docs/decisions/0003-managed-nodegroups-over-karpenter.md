# EKS managed node groups over Karpenter

- Status: proposed
- Date: 2026-05-16
- Deciders: charan
- Tags: kubernetes, eks, autoscaling

## Context and Problem Statement

The reference EKS deployment needs predictable node provisioning for CPU and GPU workloads with minimal operational overhead. Karpenter's value compounds with scale and instance-type diversity, which the reference workload does not exercise.

## Decision Drivers

- Predictable GPU node provisioning for the demo.
- Minimal operational overhead in the reference deployment.
- Karpenter's bin-packing benefits compound with scale, which the demo workload lacks.

## Considered Options

- Managed node groups (one CPU, one GPU)
- Cluster Autoscaler on managed node groups
- Karpenter

## Decision Outcome

Chosen option: "Managed node groups", with Karpenter documented as future work once workload diversity justifies it.

## Links

- [docs/architecture/05-cloud-deployment.md](../architecture/05-cloud-deployment.md)
