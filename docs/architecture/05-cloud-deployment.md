# 05 — Cloud deployment

> TODO (Phase 6): EKS topology, IRSA mapping, GPU node group, ALB ingress, ESO integration, HPA, autoscaling, Azure/GCP equivalents.

This document will cover:

- AWS reference deployment: VPC (3 AZ, public/private), EKS with managed node groups (CPU + GPU), ECR, IRSA, ALB ingress, Secrets Manager + ESO.
- GPU node group: `nvidia.com/gpu` taint + NVIDIA device plugin DaemonSet.
- HPA on `inference` keyed off `vllm_requests_running`.
- Network and IAM diagram.
- Azure equivalent: AKS + Azure OpenAI + Azure AI Search + Key Vault.
- GCP equivalent: GKE Autopilot + Vertex AI + Vertex Vector Search + Secret Manager.
- Cost notes for staying under the $30 build target.
