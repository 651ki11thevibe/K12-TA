#!/usr/bin/env bash
set -Eeuo pipefail

port="${PORT:-8080}"
image_path="${1:-}"

if [[ -z "$image_path" || ! -f "$image_path" ]]; then
  echo "usage: PORT=8080 $0 /absolute/or/relative/path/to/question.jpg" >&2
  exit 2
fi

curl -N -X POST "http://localhost:${port}/exam_generate" \
  -F "case_id=1" \
  -F "question_image=@${image_path}"
