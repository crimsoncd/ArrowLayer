#!/usr/bin/env bash
# Run from the project root with the Qwen training environment activated.
set -euo pipefail

mode=${1:-help}
if (( $# )); then shift; fi
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export CACHE=${CACHE:-outputs/cache_edit_only}
export RUN=${RUN:-outputs/direction_edit_only}

case "$mode" in
  cache)
    exec bash "$root/scripts/mixed.sh" cache "$@" --edit-only --cache-dropout
    ;;
  train)
    # Keep the task ratio fixed even with a mixed cache or inherited GEN_RATIO.
    dirs=()
    while (( $# )) && [[ $1 != --* ]]; do
      dirs+=("$1")
      shift
    done
    if (( ! ${#dirs[@]} )); then dirs=("$CACHE"); fi
    launch=(python)
    if (( ${NPROC:-4} > 1 )); then
      launch=(accelerate launch --multi_gpu --num_processes "${NPROC:-4}")
    fi
    exec "${launch[@]}" "$root/train_direction_lora.py" \
      --model-dir "${MODEL_DIR:-/remote-home/Zhangkaile/models/Qwen-Image-2.1}" \
      --output-dir "$RUN" --cache-dir "${dirs[@]}" \
      --drop-reference-prob "${DROP_REFERENCE_PROB:-0.1}" \
      --drop-prompt-prob "${DROP_PROMPT_PROB:-0.1}" \
      --drop-direction-prob "${DROP_DIRECTION_PROB:-0.1}" \
      --num-epochs "${EPOCHS:-5}" --lora-rank 32 --lora-alpha 32 \
      --learning-rate 1e-4 --encoder-learning-rate 1e-3 \
      --save-steps 2000 --seed 45 "$@" --generation-ratio 0
    ;;
  *)
    echo "Usage: bash scripts/edit_only.sh cache file1.json [file2.json ...] [options]"
    echo "       NPROC=4 bash scripts/edit_only.sh train [cache-dir ...] [options]"
    echo "Independent probabilities: DROP_REFERENCE_PROB, DROP_PROMPT_PROB, DROP_DIRECTION_PROB (default 0.1 each)"
    [[ $mode == help ]]
    ;;
esac
