#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HOME="${HF_HOME:-/workspace/.cache/huggingface}"
export PYTHONUNBUFFERED=1
exec "${PYTHON_BIN:-python}" -m uvicorn backend.server:app --host 0.0.0.0 --port "${PORT:-8000}" --workers 1 --proxy-headers
