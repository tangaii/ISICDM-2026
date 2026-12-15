#!/usr/bin/env bash
set -euo pipefail
PROJECT="$(cd -- "$(dirname -- "$0")/.." && pwd)"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PROJECT/code"
exec "${PYTHON:-python3}" -m evaluation.validate_development "$@"
