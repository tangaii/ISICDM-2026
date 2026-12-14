#!/usr/bin/env bash
set -euo pipefail
PROJECT="$(cd -- "$(dirname -- "$0")/.." && pwd)"
export PYTHONDONTWRITEBYTECODE=1
exec env -u PYTHONPATH "${PYTHON:-python3}" "$PROJECT/code/infer.py" "$@"
