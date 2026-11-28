#!/usr/bin/env bash
set -euo pipefail

: "${NOVA_OPEN_MODEL_ID:=Qwen/Qwen3.8-27B}"
: "${MAX_MODEL_LEN:=32768}"
: "${PORT:=8000}"

if [[ -z "${NOVA_INFERENCE_API_KEY:-}" ]]; then
  echo "NOVA_INFERENCE_API_KEY must be set; refusing to start an unauthenticated model API." >&2
  exit 1
fi

exec vllm serve "${NOVA_OPEN_MODEL_ID}" \
  --host 0.0.0.0 \
  --port "${PORT}" \
  --served-model-name "${NOVA_OPEN_MODEL_ID}" \
  --max-model-len "${MAX_MODEL_LEN}" \
  --api-key "${NOVA_INFERENCE_API_KEY}"
