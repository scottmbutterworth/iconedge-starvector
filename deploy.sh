#!/usr/bin/env bash
# Create/update the IconEdge StarVector HF Inference Endpoint.
# Requires: HF_TOKEN in env (or ~/.cache/huggingface/token), curl, jq.
set -euo pipefail

NAME="iconedge-starvector"
REPO="scottmbutterworth2026/iconedge-starvector"
REGION="${REGION:-us-east-1}"          # model is hosted region:us
VENDOR="aws"
INSTANCE="${INSTANCE:-nvidia-t4}"      # 1B fp16 fits easily in 16 GB
TOKEN="${HF_TOKEN:-$(cat ~/.cache/huggingface/token 2>/dev/null)}"

payload=$(jq -n \
  --arg name "$NAME" --arg repo "$REPO" --arg region "$REGION" \
  --arg vendor "$VENDOR" --arg instance "$INSTANCE" '{
    name: $name,
    repository: $repo,
    framework: "custom",
    task: "text-generation",
    vendor: $vendor,
    region: $region,
    type: "protected",
    accelerator: "gpu",
    instance_type: $instance,
    instance_size: "x1",
    autoscaling: { min_replica: 0, max_replica: 1, scale_to_zero_seconds: 900 }
  }')

# Update if it exists, create if not
existing=$(curl -s -H "Authorization: Bearer $TOKEN" \
  "https://api.huggingface.co/api/inference-endpoints/$NAME?namespace=scottmbutterworth2026" | jq -r '.name // empty')

if [ -n "$existing" ]; then
  curl -s -X PUT -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
    "https://api.huggingface.co/api/inference-endpoints/$NAME?namespace=scottmbutterworth2026" \
    -d "$payload" | jq '{name, status: .status.state, url: .status.url}'
else
  curl -s -X POST -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
    "https://api.huggingface.co/api/inference-endpoints" \
    -d "$payload" | jq '{name, status: .status.state, url: .status.url}'
fi
