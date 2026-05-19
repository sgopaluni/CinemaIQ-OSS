#!/usr/bin/env bash
# Spin up the EC2 Spot vLLM box and wait for it to be ready.
set -euo pipefail

readonly REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
readonly TF_DIR="${REPO_ROOT}/infra/terraform/inference-ec2-spot"

if [[ ! -f "${TF_DIR}/terraform.tfvars" ]]; then
    echo "error: ${TF_DIR}/terraform.tfvars is missing" >&2
    echo "       copy terraform.tfvars.example to terraform.tfvars and fill in hf_token + allowed_ingress_cidrs" >&2
    exit 1
fi

cd "${TF_DIR}"

terraform init -input=false
terraform apply -auto-approve

PUBLIC_IP="$(terraform output -raw public_ip)"
BASE_URL="$(terraform output -raw openai_base_url)"
INSTANCE_ID="$(terraform output -raw instance_id)"

cat <<EOF

==> EC2 Spot vLLM provisioned
    instance_id:      ${INSTANCE_ID}
    public_ip:        ${PUBLIC_IP}
    openai_base_url:  ${BASE_URL}

==> Model download is happening on the box. First boot takes ~3-5 min for Gemma 4 2B.
    Tail logs:  aws ssm start-session --target ${INSTANCE_ID}   then  docker logs -f vllm
    Or:         aws logs tail /cinemaiq/vllm --follow

==> Waiting for vLLM /v1/models to return 200 (timeout: 10 min)...
EOF

API_KEY="$(grep '^vllm_api_key' terraform.tfvars | sed -E 's/.*=\s*"(.*)"/\1/' || echo "local-dev")"
deadline=$(( $(date +%s) + 600 ))
while (( $(date +%s) < deadline )); do
    if curl -fsS -m 5 -H "Authorization: Bearer ${API_KEY}" "${BASE_URL}/models" >/dev/null 2>&1; then
        echo "==> vLLM is ready."
        echo
        echo "Point CinemaIQ at it:"
        echo "  export INFERENCE_URL=\"${BASE_URL}\""
        echo "  export VLLM_BASE_URL=\"${BASE_URL}\""
        echo "  export VLLM_API_KEY=\"${API_KEY}\""
        exit 0
    fi
    sleep 10
done

echo "error: vLLM did not become ready within 10 minutes." >&2
echo "       Check: aws logs tail /cinemaiq/vllm --since 15m" >&2
exit 1
