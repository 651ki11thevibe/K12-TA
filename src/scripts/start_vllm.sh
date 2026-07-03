#!/usr/bin/env bash
set -Eeuo pipefail

export MODEL_PATH="${MODEL_PATH:-/model}"
export MODEL_NAME="${MODEL_NAME:-$MODEL_PATH}"

args=(
  "$MODEL_PATH"
  --host 0.0.0.0
  --port 8000
  --served-model-name "$MODEL_NAME"
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.85}"
  --max-model-len "${MAX_MODEL_LEN:-8192}"
  --max-num-seqs "${MAX_NUM_SEQS:-1}"
  --enable-prefix-caching
  --limit-mm-per-prompt '{"image": 1}'
)

if [[ -n "${REASONING_PARSER:-}" ]]; then
  args+=(--reasoning-parser "$REASONING_PARSER")
fi

exec vllm serve "${args[@]}"
