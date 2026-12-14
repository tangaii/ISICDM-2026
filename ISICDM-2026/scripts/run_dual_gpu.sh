#!/usr/bin/env bash
set -euo pipefail
PROJECT="$(cd -- "$(dirname -- "$0")/.." && pwd)"
input=()
output=
config=()
trace=()
while (( $# )); do
    case "$1" in
        --input-dir|--case-list|--input-manifest)
            input+=("$1" "$2")
            shift 2
            ;;
        --config)
            config=("$1" "$2")
            shift 2
            ;;
        --output-dir)
            output="$2"
            shift 2
            ;;
        --formal)
            input+=("$1")
            shift
            ;;
        --trace-components)
            trace+=("$1")
            shift
            ;;
        *)
            printf 'Unknown dual-GPU option %s\n' "$1" >&2
            exit 2
            ;;
    esac
done
if [[ -z "$output" || " ${input[*]} " != *" --input-dir "* ]]; then
    printf 'Supply --input-dir and --output-dir with at least two NCCT cases.\n' >&2
    exit 2
fi
device0=${GPU0:-0}
device1=${GPU1:-1}
if [[ "$device0" == "$device1" ]]; then
    printf 'Select two distinct PPU devices using GPU0 and GPU1.\n' >&2
    exit 2
fi
common=("${input[@]}" "${config[@]}" --output-dir "$output" "${trace[@]}" --shards 2)
CUDA_VISIBLE_DEVICES="$device0" "$PROJECT/scripts/run_inference.sh" "${common[@]}" --shard 0 &
first=$!
CUDA_VISIBLE_DEVICES="$device1" "$PROJECT/scripts/run_inference.sh" "${common[@]}" --shard 1 &
second=$!
trap 'kill -TERM "$first" "$second" 2>/dev/null || true; exit 130' INT TERM
status=0
wait "$first" || status=$?
wait "$second" || status=$?
if (( status != 0 )); then
    exit "$status"
fi
components=()
if (( ${#trace[@]} )); then
    components=(--require-components)
fi
exec "$PROJECT/scripts/verify.sh" "${input[@]}" "${config[@]}" --run-dir "$output" --merge-shards 2 "${components[@]}"
