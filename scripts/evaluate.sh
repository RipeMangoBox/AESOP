#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
output=${1:-runs}
if (( $# > 0 )); then shift; fi

for model in aesop aesop_2 aesop_3; do
    python -m aesop.evaluate --weights "checkpoints/$model.pt" \
        --output "$output/$model" "$@"
done
