#!/usr/bin/env bash
set -euo pipefail
PROJECT="$(cd -- "$(dirname -- "$0")/.." && pwd)"
generation=()
data=
run=
folds=
pretrained=()
while (( $# )); do
    case "$1" in
        --adaptation-plan|--reference-contexts|--reference-masks)
            generation+=("$1" "$2")
            ;;
        --data-run)
            data="$2"
            ;;
        --run)
            run="$2"
            ;;
        --folds)
            folds="$2"
            ;;
        --pretrained)
            pretrained=("$1" "$2")
            ;;
        *)
            printf 'Unknown training option %s\n' "$1" >&2
            exit 2
            ;;
    esac
    shift 2
done
if [[ -z "$data" || -z "$run" || -z "$folds" ]]; then
    printf 'Supply --data-run, --run, and the original --folds manifest.\n' >&2
    exit 2
fi
"$PROJECT/scripts/train_generation.sh" --data-run "$data" --run "$run/generation" "${generation[@]}"
common=(--data-run "$data" --generation-config "$run/generation/generation_system.json"
        --run "$run/classification" "${pretrained[@]}")
"$PROJECT/scripts/train_classification.sh" "${common[@]}"
exec "$PROJECT/scripts/cross_validate.sh" "${common[@]}" --folds "$folds"
