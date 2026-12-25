#!/usr/bin/env bash
# Run from the project root with the Qwen training environment activated.
set -euo pipefail

mode=${1:-help}
if (( $# )); then shift; fi
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
model=${MODEL_DIR:-/remote-home/Zhangkaile/models/Qwen-Image-2.1}
cache=${CACHE:-outputs/cache_generate_only}
run=${RUN:-outputs/direction_generate_only}
size=${SIZE:-512}
ckpt=${CKPT:-final}

case "$mode" in
  cache)
    python "$root/scripts/prepare_direction_cache.py" \
      --model-dir "$model" --output-dir "$cache" --height "$size" --width "$size" \
      --metadata-path "$@"
    ;;
  train)
    dirs=()
    while (( $# )) && [[ $1 != --* ]]; do
      dirs+=("$1")
      shift
    done
    if (( ! ${#dirs[@]} )); then dirs=("$cache"); fi
    launch=(python)
    if (( ${NPROC:-4} > 1 )); then
      launch=(accelerate launch --multi_gpu --num_processes "${NPROC:-4}")
    fi
    nohup "${launch[@]}" "$root/train_direction_lora.py" \
      --model-dir "$model" --output-dir "$run" --cache-dir "${dirs[@]}" \
      --generation-ratio "${GEN_RATIO:-1}" --num-epochs "${EPOCHS:-5}" \
      --lora-rank 32 --lora-alpha 32 --learning-rate 1e-4 --encoder-learning-rate 1e-3 \
      --save-steps 999999 --seed 45 "$@"
    ;;
  eval|counter)
    script=evaluate_direction.py
    if [[ $mode == counter ]]; then script=evaluate_direction_counter.py; fi
    python "$root/scripts/$script" --model-dir "$model" \
      --lora "$run/lora-$ckpt.safetensors" \
      --direction-encoder "$run/direction_encoder-$ckpt.safetensors" \
      --output-dir "${EVAL_DIR:-$run/$mode-$ckpt}" \
      --height "$size" --width "$size" --steps 25 --seed 0 --metadata-path "$@"
    ;;
  *)
    echo "Usage: bash scripts/mixed.sh cache|eval|counter file1.json [file2.json ...] [options]"
    echo "       GEN_RATIO=0.5 NPROC=4 bash scripts/mixed.sh train [cache-dir ...] [options]"
    [[ $mode == help ]]
    ;;
esac
