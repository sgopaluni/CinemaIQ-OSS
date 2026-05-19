#!/bin/bash
# CinemaIQ vLLM on EC2 Spot — user data.
# Runs on the AWS Deep Learning AMI which already has Docker + NVIDIA drivers
# + NVIDIA container toolkit installed.
set -euxo pipefail

exec > >(tee -a /var/log/cinemaiq-userdata.log) 2>&1
echo "[cinemaiq] starting user-data at $(date -u +%FT%TZ)"

# Make sure the docker daemon is running and that ubuntu user is in docker group.
systemctl enable --now docker
usermod -aG docker ubuntu || true

# HuggingFace cache lives on the larger ephemeral disk (250GB on g5).
HF_HOME=/opt/dlami/nvme/hf-cache
mkdir -p "$HF_HOME"
chown -R ubuntu:ubuntu /opt/dlami/nvme || true

# Pull vLLM image. Retry once on the (common) transient EC2->ECR/dockerhub flake.
for i in 1 2 3; do
  if docker pull "${vllm_image}"; then
    break
  fi
  echo "[cinemaiq] docker pull failed (attempt $i) — sleeping 10s"
  sleep 10
done

# Tear down any previous container (idempotency for instance recycles).
docker rm -f vllm 2>/dev/null || true

HF_ENV_ARG=""
%{ if hf_token != "" ~}
HF_ENV_ARG="-e HUGGING_FACE_HUB_TOKEN=${hf_token}"
%{ endif ~}

# shellcheck disable=SC2086
docker run -d \
  --name vllm \
  --restart unless-stopped \
  --gpus all \
  -p 8000:8000 \
  -v "$HF_HOME":/root/.cache/huggingface \
  $HF_ENV_ARG \
  --log-driver=awslogs \
  --log-opt awslogs-region=${aws_region} \
  --log-opt awslogs-group=/cinemaiq/vllm \
  --log-opt awslogs-create-group=true \
  --log-opt awslogs-stream=$(hostname)-vllm \
  "${vllm_image}" \
  --model "${model_id}" \
  --api-key "${vllm_api_key}" \
  --max-model-len ${max_model_len} \
  --gpu-memory-utilization ${gpu_memory_utilization} \
  --host 0.0.0.0 \
  --port 8000

echo "[cinemaiq] vLLM container launched. First boot downloads the model (~8 GB for Gemma 4 E4B)."
echo "[cinemaiq] tail with:  docker logs -f vllm"
echo "[cinemaiq] readiness:  curl http://localhost:8000/v1/models -H 'Authorization: Bearer ${vllm_api_key}'"
