#!/usr/bin/env bash
# Destroy all billable AWS resources from the dev stack.
# Fully implemented in Phase 6. Required by the spec's quality bar.
set -euo pipefail

readonly REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
readonly TF_DIR="${REPO_ROOT}/infra/terraform/dev"

ENVIRONMENT="${ENVIRONMENT:-dev}"
AWS_REGION="${AWS_REGION:-us-east-1}"

require() {
    command -v "$1" >/dev/null 2>&1 || {
        echo "error: required command '$1' not found in PATH" >&2
        exit 1
    }
}

confirm() {
    local prompt="${1:-Are you sure? [y/N]}"
    read -r -p "${prompt} " response
    case "${response}" in
        [yY][eE][sS]|[yY]) return 0 ;;
        *) echo "aborted." ; return 1 ;;
    esac
}

main() {
    echo "==> CinemaIQ tear-down (env=${ENVIRONMENT}, region=${AWS_REGION})"
    echo "This will destroy the VPC, EKS cluster, ECR repos, and IAM roles for the ${ENVIRONMENT} stack."
    confirm "Proceed?" || exit 1

    require aws
    require terraform
    require helm

    echo "TODO (Phase 6): helm uninstall cinemaiq"
    echo "TODO (Phase 6): terraform destroy -auto-approve in ${TF_DIR}"
    echo "TODO (Phase 6): aws ecr delete-repository --force for each repo"
}

main "$@"
