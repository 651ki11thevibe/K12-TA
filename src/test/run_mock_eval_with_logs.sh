#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

DATASET="${DATASET:-/mnt/data/i-huzhenyuan/projects/test_assist/data/eeval_vision_photo_test}"
BASE_URL="${BASE_URL:-http://127.0.0.1:6580}"
CNAME="${CNAME:-exam-assistant}"
SKIP_DOCKER_LOGS="${SKIP_DOCKER_LOGS:-0}"
STAMP="$(date '+%Y%m%d-%H%M%S')"
OUT_DIR="${OUT_DIR:-$(pwd)/mock_eval_runs/${STAMP}}"

resolve_out_dir() {
  local base="$1"
  local candidate="$base"
  local index=1

  while [[ -e "$candidate" ]]; do
    if [[ -d "$candidate" ]] && [[ -z "$(find "$candidate" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
      printf '%s\n' "$candidate"
      return 0
    fi
    candidate="$(printf '%s_%03d' "$base" "$index")"
    index=$((index + 1))
  done

  printf '%s\n' "$candidate"
}

OUT_DIR="$(resolve_out_dir "${OUT_DIR}")"
mkdir -p "${OUT_DIR}"

log_pid=""
cleanup() {
  if [[ -n "${log_pid}" ]]; then
    kill "${log_pid}" 2>/dev/null || true
    wait "${log_pid}" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

echo "[INFO] output_dir=${OUT_DIR}"
echo "[INFO] dataset=${DATASET}"
echo "[INFO] base_url=${BASE_URL}"
echo "[INFO] container=${CNAME}"
echo "[INFO] skip_docker_logs=${SKIP_DOCKER_LOGS}"

container_args=()
if [[ "${SKIP_DOCKER_LOGS}" == "1" ]]; then
  echo "[INFO] skip docker logs by SKIP_DOCKER_LOGS=1"
elif docker inspect "${CNAME}" >/dev/null 2>&1; then
  docker logs --since 0s -f "${CNAME}" > "${OUT_DIR}/container.follow.log" 2>&1 &
  log_pid="$!"
  echo "[INFO] following docker logs -> ${OUT_DIR}/container.follow.log"
  container_args=(--container-name "${CNAME}")
else
  echo "[WARN] container ${CNAME} not found; skip docker logs follow" >&2
fi

MOCK_EVAL_OUTPUT_DIR_PREPARED=1 python3 "${SCRIPT_DIR}/mock_platform_eval.py" \
  --dataset "${DATASET}" \
  --base-url "${BASE_URL}" \
  --output-dir "${OUT_DIR}" \
  "${container_args[@]}" \
  "$@" 2>&1 | tee "${OUT_DIR}/eval.stdout.log"
