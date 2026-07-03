#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

exec uvicorn app.main:app \
  --app-dir "$PROJECT_ROOT" \
  --host 0.0.0.0 \
  --port 80
