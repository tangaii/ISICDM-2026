#!/usr/bin/env bash
set -euo pipefail
PROJECT="$(cd -- "$(dirname -- "$0")/.." && pwd)"
exec "$PROJECT/scripts/train_classification.sh" --cross-validate "$@"
