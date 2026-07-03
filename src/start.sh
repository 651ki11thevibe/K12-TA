#!/usr/bin/env bash
set -Eeuo pipefail

export MODEL_PATH="${MODEL_PATH:-/model}"
export MODEL_NAME="${MODEL_NAME:-$MODEL_PATH}"

source_root="/app"
if [[ -d "/app/src/app" && -d "/app/src/scripts" ]]; then
  source_root="/app/src"
fi
export PYTHONPATH="${source_root}${PYTHONPATH:+:$PYTHONPATH}"

vllm_pid=""
api_pid=""

cleanup() {
  trap - EXIT INT TERM
  [[ -z "$api_pid" ]] || kill "$api_pid" 2>/dev/null || true
  [[ -z "$vllm_pid" ]] || kill "$vllm_pid" 2>/dev/null || true
  [[ -z "$api_pid" ]] || wait "$api_pid" 2>/dev/null || true
  [[ -z "$vllm_pid" ]] || wait "$vllm_pid" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

"${source_root}/scripts/start_vllm.sh" &
vllm_pid=$!

"${source_root}/scripts/start_api.sh" &
api_pid=$!

set +e
wait -n "$vllm_pid" "$api_pid"
status=$?
set -e
cleanup
exit "$status"
