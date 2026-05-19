# dev — Terraform stack

> TODO (Phase 6): single minimal stack with VPC (3 AZ, public/private), EKS (managed node groups — one CPU, one GPU with `nvidia.com/gpu` taint), ECR repos, IRSA roles, Bedrock IAM policies, Secrets Manager.

Files that will land in Phase 6:

- `main.tf`
- `variables.tf`
- `outputs.tf`
- `vpc.tf`
- `eks.tf`
- `irsa.tf`
- `ecr.tf`
- `secrets.tf`
- `versions.tf`
- `terraform.tfvars.example`

See [docs/architecture/05-cloud-deployment.md](../../../docs/architecture/05-cloud-deployment.md) for the target topology.
