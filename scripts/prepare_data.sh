#!/usr/bin/env bash
set -euo pipefail
PROJECT="$(cd -- "$(dirname -- "$0")/.." && pwd)"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PROJECT/code"
exec "${PYTHON:-python3}" -m datasets.prepare "$@"
