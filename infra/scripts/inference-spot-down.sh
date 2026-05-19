#!/usr/bin/env bash
# Destroy the EC2 Spot vLLM box.
set -euo pipefail

readonly REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
readonly TF_DIR="${REPO_ROOT}/infra/terraform/inference-ec2-spot"

cd "${TF_DIR}"
terraform destroy -auto-approve
echo
echo "==> EC2 Spot vLLM destroyed. CloudWatch log group /cinemaiq/vllm is preserved."
echo "    To remove it: aws logs delete-log-group --log-group-name /cinemaiq/vllm"
