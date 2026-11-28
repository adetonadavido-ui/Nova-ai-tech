#!/usr/bin/env bash
set -euo pipefail

: "${NOVA_OPEN_MODEL_ID:=Qwen/Qwen3.8-27B}"
: "${MAX_MODEL_LEN:=32768}"
: "${PORT:=8000}"

if [[ -z "${NOVA_INFERENCE_API_KEY:-}" ]]; then
  echo "NOVA_INFERENCE_API_KEY must be set; refusing to start an unauthenticated model API." >&2
  exit 1
fi

VLLM_ARGS=(
  "${NOVA_OPEN_MODEL_ID}"
  --host 0.0.0.0
  --port "${PORT}"
  --served-model-name "${NOVA_OPEN_MODEL_ID}"
  --max-model-len "${MAX_MODEL_LEN}"
  --api-key "${NOVA_INFERENCE_API_KEY}"
)

# Optional adapter loading is fail-closed: a release manifest exported from
# the local approval registry must exist, be marked active/reviewed, and match
# the exact base model configured for this server.
if [[ -n "${NOVA_LORA_RELEASE_MANIFEST:-}" ]]; then
  if [[ ! -f "${NOVA_LORA_RELEASE_MANIFEST}" ]]; then
    echo "Configured NOVA_LORA_RELEASE_MANIFEST does not exist; refusing to start." >&2
    exit 1
  fi
  ADAPTER_INFO="$(python /opt/nova/validate_adapter_release.py "${NOVA_LORA_RELEASE_MANIFEST}" "${NOVA_OPEN_MODEL_ID}")"
  IFS='|' read -r ADAPTER_NAME ADAPTER_PATH <<< "${ADAPTER_INFO}"
  VLLM_ARGS+=(--enable-lora --max-lora-rank 16 --lora-modules "${ADAPTER_NAME}=${ADAPTER_PATH}")
fi

exec vllm serve "${VLLM_ARGS[@]}"
