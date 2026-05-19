#!/usr/bin/env bash
# Bring up the dev EKS stack and install the umbrella Helm chart.
# Fully implemented in Phase 6. Phase 1 ships the entry point so the
# Makefile target compiles and so the script's interface is fixed early.
set -euo pipefail

readonly REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
readonly TF_DIR="${REPO_ROOT}/infra/terraform/dev"
readonly HELM_DIR="${REPO_ROOT}/infra/helm/cinemaiq"
readonly VALUES_DIR="${REPO_ROOT}/infra/helm/values"

ENVIRONMENT="${ENVIRONMENT:-dev}"
AWS_REGION="${AWS_REGION:-us-east-1}"

require() {
    command -v "$1" >/dev/null 2>&1 || {
        echo "error: required command '$1' not found in PATH" >&2
        exit 1
    }
}

main() {
    echo "==> CinemaIQ bootstrap-eks (env=${ENVIRONMENT}, region=${AWS_REGION})"
    require aws
    require terraform
    require kubectl
    require helm

    echo "TODO (Phase 6): terraform apply in ${TF_DIR}"
    echo "TODO (Phase 6): aws eks update-kubeconfig --region ${AWS_REGION} --name cinemaiq-${ENVIRONMENT}"
    echo "TODO (Phase 6): helm upgrade --install cinemaiq ${HELM_DIR} -f ${VALUES_DIR}/${ENVIRONMENT}.yaml"
    echo "TODO (Phase 6): install AWS Load Balancer Controller, External Secrets Operator, NVIDIA device plugin DaemonSet"
}

main "$@"
