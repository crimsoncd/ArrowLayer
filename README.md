# Standalone Qwen-Image-2.1

Clean, self-contained inference and training codebase for **Qwen-Image-2.1** (4-channel RGBA Text-to-Image and Image Editing) with **zero dependency on `diffsynth` or `diffusers`**.

## Project Layout

```
qwen_image_raw/
├── qwen_image_21/
│   ├── __init__.py       # Public exports
│   ├── weights.py        # Local safetensors/config loading & saving
│   ├── attention.py      # FlexAttention / PyTorch SDPA & gradient checkpointing
│   ├── dit.py            # QwenImage21DiT (32-layer single-stream block-causal DiT + 3D RoPE)
│   ├── vae.py            # QwenImage21VAE (64-channel RGBA causal 3D VAE with tiling)
│   ├── text_encoder.py   # QwenImage21TextEncoder (Qwen3-VL pre-norm hidden-state extractor)
│   ├── scheduler.py      # QwenImage21FlowMatchScheduler (dynamic exponential shifting)
│   ├── lora.py           # DiffSynth/PEFT-compatible LoRA injection, fusion & extraction
│   ├── mixed.py          # Multi-file metadata, memory-mapped caches and task sampling
│   ├── direction.py      # Direction metadata parsing, prompt text & DirectionEncoder
│   ├── pipeline.py       # QwenImage21Pipeline (inference + Flow-Matching SFT training loss)
│   └── dataset.py        # QwenImage21Dataset (.json / .jsonl / .csv, RGBA + edit_image)
├── inference.py          # Standalone CLI for T2I, Image Editing, and LoRA inference
├── train.py              # Standalone Accelerate training CLI (LoRA & full fine-tuning)
├── train_direction_lora.py # Direction-conditioned LoRA + DirectionEncoder training
├── scripts/
│   ├── mixed.sh          # Cache, train and evaluate mixed generation/editing datasets
│   ├── edit_only.sh      # Cache and train edit samples with condition dropout
│   ├── Illustration_Layout_Planner.txt  # System prompt for one-shot JSON layer plans
│   ├── generate_layout_plan.py  # Call OpenRouter LLM to produce a validated layout plan
│   ├── prepare_direction_cache.py  # Cache VAE latents and text embeddings for training
│   ├── evaluate_direction.py       # Generate test layers with direction overlays
│   ├── compare_eval_summaries.py   # Compare evaluation metrics across runs
│   └── make_montage.py             # Build side-by-side comparison montages
└── README.md
```

## Quick Start: Inference

### Text-to-Image (RGBA with transparency)

```bash
/remote-home/Zhangkaile/miniconda3/envs/JoyNew/bin/python inference.py \
  --model-dir /remote-home/Zhangkaile/models/Qwen-Image-2.1 \
  --prompt "This is an RGBA image with transparency. A cute cartoon dragon sticker. The image has alpha channel and the background is transparent." \
  --width 1024 --height 1024 --steps 40 --seed 1437 \
  --output outputs/dragon.png
```

### Image Editing

```bash
/remote-home/Zhangkaile/miniconda3/envs/JoyNew/bin/python inference.py \
  --model-dir /remote-home/Zhangkaile/models/Qwen-Image-2.1 \
  --prompt "Add a red wizard hat to the dragon, keeping the transparent background." \
  --edit-image outputs/dragon.png \
  --width 1024 --height 1024 --steps 40 --seed 42 \
  --output outputs/dragon_hat.png
```

### Inference with a LoRA Checkpoint

Compatible with LoRA `.safetensors` checkpoints trained either by this repo's `train.py` or by `DiffSynth-Studio`:

```bash
/remote-home/Zhangkaile/miniconda3/envs/JoyNew/bin/python inference.py \
  --lora path/to/epoch-4.safetensors --lora-alpha 1.0 \
  --prompt "..." --edit-image ref.png --width 512 --height 512 --output out.png
```

For tighter GPU memory budgets, pass `--cpu-offload` and/or `--no-flex-attention` (uses per-segment SDPA without building a block mask).

## Quick Start: Training

### LoRA Training (Image Editing or T2I)

```bash
/remote-home/Zhangkaile/miniconda3/envs/JoyNew/bin/python train.py \
  --model-dir /remote-home/Zhangkaile/models/Qwen-Image-2.1 \
  --dataset-base-path /path/to/dataset \
  --dataset-metadata-path /path/to/metadata.json \
  --max-pixels 262144 \
  --dataset-repeat 10 \
  --mode lora --lora-rank 32 \
  --learning-rate 1e-4 --num-epochs 5 \
  --output-dir ./outputs/lora_run
```

### Multi-GPU / Full DiT Fine-Tuning

```bash
/remote-home/Zhangkaile/miniconda3/envs/JoyNew/bin/accelerate launch train.py \
  --model-dir /remote-home/Zhangkaile/models/Qwen-Image-2.1 \
  --dataset-base-path /path/to/dataset \
  --dataset-metadata-path /path/to/metadata.json \
  --mode full --learning-rate 1e-5 --num-epochs 2 \
  --output-dir ./outputs/full_run
```

## Direction-Conditioned Layer Generation

### Generating JSON layout plans

`scripts/generate_layout_plan.py` sends `scripts/Illustration_Layout_Planner.txt` as the system prompt and a creative brief as the user message to OpenRouter (default model `tencent/hy4.1-flash`, reasoning enabled). It validates the returned JSON against the planner's output contract, retries once with the validation error while preserving `reasoning_details`, and writes the plan to `outputs/layout_plans/<file_name stem>.json` by default. With no `--brief` or `--brief-file`, it picks a random theme from `DEFAULT_BRIEFS` and assigns a random three-digit `file_name`. The API key comes from `OPENROUTER_API_KEY` or `--api-key`; `file_name` is read from a `File name: ...` line in the brief, from `--file-name`, or defaults to `"001.png"` for an explicit brief. Pass `--reference-image` to include a reference image in the request.

```bash
export OPENROUTER_API_KEY=...
python scripts/generate_layout_plan.py \
  --brief "Create a conceptual editorial illustration about the collaboration between artificial intelligence and humans in sustainable agriculture. File name: 002.png" \
  --output outputs/layout_plans/002.json
```

### DS-Codex training baseline

**Rebuild the cache in a new directory and train a fresh DirectionEncoder.** The previous
geometry-only encoder and cache lack name embeddings and spatial gates. For an independent
baseline, start both LoRA and the encoder from scratch. To continue a DS-Codex run, pass
`--lora-checkpoint` and `--direction-checkpoint` from the same step. These load weights only.
The optimization objective is still the timestep-weighted Flow Matching velocity MSE.

Each direction is named and ordered from tail to head. Coordinates run from 0 to 1000
on the original full canvas, with y increasing downwards.

```json
[
  {"Head": [[760, 550], [748, 561]]},
  {"Left leg": [[728, 673], [716, 819]]},
  {"Right leg": [[760, 692], [780, 819]]}
]
```

- **Canvas.** Use full-canvas references registered to the target. Cache preparation and
  evaluation resize the full RGBA target and references to fit the requested size with
  transparent padding. Both endpoints use the same rounded size and integer offsets as the
  target. In standalone edit inference, supply coordinates on the first reference canvas.
  For text-to-image generation use the output canvas. Output dimensions round up to multiples
  of 32. With equal aspect ratios the normalized coordinates stay unchanged.
- **Ordering.** Sort by name, tail and head before constructing the augmented prompt, name
  embeddings and geometry tensors. Up to eight arrows are retained, with a warning on
  overflow. On the pipeline API, `None` disables direction conditioning and `[]` uses an
  explicit empty prompt suffix with zero direction tokens and spatial signal.
- **Semantic tokens.** Encode each name in isolation with frozen Qwen3-VL. Mean-pool the
  pre-final-norm hidden states over the name tokens only. Cache preparation reuses repeated
  names within a shard and stores padded BF16 embeddings alongside the prompt, coordinates,
  mask and image latents. Training needs only the DiT and DirectionEncoder. The encoder projects
  each name to 128 features, concatenates 45 geometric and Fourier features and passes them
  through a shared MLP. The projected tokens enter the DiT after `txt_in` with masked padding.
- **Spatial conditioning.** A shared network combines each arrow representation with nine
  geometric features per latent cell. A normalized weighted sum over valid arrows uses
  Gaussian endpoint and line proximity plus a 0.02 floor. The resulting unit-RMS map is
  added only to target tokens before blocks 0, 8, 16 and 24 of the 32-block DiT. The four
  trainable gains start at 0.25, 0.025, 0.025 and 0.025 and are saved with the encoder.
  Prefix KV caching remains available.
- **Precision and LoRA.** The frozen DiT defaults to BF16. Trainable LoRA and encoder
  parameters, AdamW moments and timestep values use FP32. New LoRA files include per-layer
  alpha. Training uses `alpha / rank`, and inference `--lora-alpha` is an additional multiplier
  (default 1). For old files missing alpha, pass the original ratio at inference if it differs
  from 1. When resuming an old file, set the original training alpha and rank.

### Edit-only training with condition dropout

Run from the repository root in the training environment. Use a fresh cache directory.
The wrapper filters out rows without references before sharding and fixes the generation
ratio at zero during training, even when given a mixed cache. Rows with `direction: []`
and an `edit_image` are still edits.

```bash
export MODEL_DIR=/remote-home/Zhangkaile/models/Qwen-Image-2.1
export CACHE=outputs/cache_edit_only
export RUN=outputs/direction_edit_only
bash scripts/edit_only.sh cache /path/to/train.json

# Each probability defaults to 0.1. Set any of them to 0 to disable that drop.
NPROC=4 DROP_REFERENCE_PROB=0.1 DROP_PROMPT_PROB=0.1 DROP_DIRECTION_PROB=0.1 \
  bash scripts/edit_only.sh train
```

Each sample visit draws three independent decisions, so several conditions can be
dropped together. Reference dropout removes all reference latents and uses a prompt
encoded without images. Prompt dropout clears the original instruction, preserving the
direction suffix if enabled. Direction dropout removes the suffix and masks the arrow
names, coordinates, tokens and spatial signal. The target and original task stay fixed.
See `training_args.json` for probabilities and `stats-epoch-N.json` for global drop counts.

Qwen3-VL encodes images and text together. The cache step uses `--cache-dropout` to
prepare all eight prompt variants per edit, increasing preprocessing time and disk use.
Training loads only the selected variant onto the device. Probabilities can change between
runs without rebuilding this cache. To reuse a standard DS-Codex cache, set all three
probabilities to zero and pass the cache directory after `train`.

Direct training and `mixed.sh` default to zero dropout. To opt in, add `--cache-dropout`
when caching and pass `--drop-reference-prob`, `--drop-prompt-prob` or `--drop-direction-prob`
with values in [0, 1] when training. Generation samples skip the reference draw.

### Mixed generation and editing

Activate the existing training environment and run from the repository root. Both tasks share
the same LoRA, semantic DirectionEncoder and Flow Matching loss. Each JSON file contains a list
of samples. A missing, null or empty `edit_image` selects generation. A reference path or a list
of paths selects editing, including rows with `direction: []`. Relative image paths are resolved
from the JSON's directory. Metadata files may also contain both tasks.

```bash
export MODEL_DIR=/remote-home/Zhangkaile/models/Qwen-Image-2.1
export CACHE=outputs/cache_mixed_512
export RUN=outputs/direction_mixed

# Supply as many training JSON files as needed in one cache invocation.
bash scripts/mixed.sh cache /path/to/gen1.json /path/to/gen2.json /path/to/edit.json

# Default training settings: 4 processes, 5 epochs, rank/alpha 32, seed 45.
CUDA_VISIBLE_DEVICES=0,1,2,3 NPROC=4 GEN_RATIO=0.5 bash scripts/mixed.sh train

# Use separate held-out data. Remove --limit-per-task for full evaluation.
bash scripts/mixed.sh eval /path/to/gen_test.json /path/to/edit_test.json --limit-per-task 10
bash scripts/mixed.sh counter /path/to/gen_test.json /path/to/edit_test.json --limit-per-task 10
```

**Reuse an existing DS-Codex edit cache.** Instead of recaching all data, prepare just the
new generation samples and pass both directories to training. Use caches from the same model
and preprocessing configuration. The older geometry-only cache is incompatible.

```bash
CACHE=outputs/cache_gen_512 bash scripts/mixed.sh cache /path/to/gen1.json /path/to/gen2.json
GEN_RATIO=0.5 bash scripts/mixed.sh train outputs/cache_gen_512 outputs/cache_ds_codex_512
```

- **Sampling.** `GEN_RATIO` is the fraction of global samples per complete epoch drawn from
  generation. For example, `GEN_RATIO=0.3` assigns 70% to editing. The quota is rounded to
  the nearest sample. Samples within a task are shuffled, cycling through that task's examples
  as needed. A larger pool can be subsampled. With `0` or `1`, only the selected task is used.
  Calling `train_direction_lora.py` directly without `--generation-ratio` uses the natural mix.
- **Epoch length.** The default is the combined size of the active datasets rounded up to
  a multiple of the process count. Set `--samples-per-epoch 6000` to fix the global budget
  for comparisons. Each process uses one sample per microbatch. Accelerate partitions one
  shared ordering. The ratio applies over a complete epoch, not each optimizer update.
  `--max-steps` and `--save-steps` count optimizer updates. Each `stats-epoch-N.json` reports
  actual global sample counts and mean loss by task, including partial epochs.
- **Caching.** Use a fresh directory per cache build. By default every 200 samples are saved
  as a separate part. Training memory-maps the tensors. For parallel preparation, give each
  worker the same ordered metadata list, output directory and `--num-shards N`, with a unique
  `--shard-index` from 0 through N-1. Finish all shards before training. Use a fresh directory
  after an interrupted cache job. Avoid loading the same data twice across old and new caches.
- **Testing.** `eval` writes predictions and overlays to `$RUN/eval-final`. `counter` uses
  direction-labeled samples, reverses the endpoints with the same seed and saves pairs under
  `$RUN/counter-final`. Both write per-row `summary.json` and per-task `summary_by_task.json`.
  Global indices follow JSON argument order. Each result includes the source file and local
  row index. Use `CKPT=step-500` to test another matched pair of checkpoints.
- **Overrides.** Use `NPROC=1` for a single GPU, `EPOCHS=...` for training duration and
  `SIZE=512` for square caching and evaluation. Additional CLI options go after the paths.
  The wrapper starts fresh by default. For a warm start, pass `--lora-checkpoint` and
  `--direction-checkpoint` from the same DS-Codex step, and choose a new `RUN`.

### Cache, train and evaluate

Run from the repository root in the training environment. Use separate directories for
different datasets, resolutions and shard counts. The training script reads every `.pt`
file in its cache directory.

```bash
export PYTHONPATH=.
MODEL_DIR=/remote-home/Zhangkaile/models/Qwen-Image-2.1
TRAIN_META=/path/to/train/metadata_direction.json
TEST_META=/remote-home/Zhangkaile/dev/Normal2/QwenImage2.1DatasetPrepare/datasets/1011-PreliminaryTest/metadata_direction.json
CACHE=outputs/cache_ds_codex_512
RUN=outputs/direction_ds_codex

python scripts/prepare_direction_cache.py \
  --model-dir "$MODEL_DIR" --metadata-path "$TRAIN_META" \
  --output-dir "$CACHE" --height 512 --width 512

CUDA_VISIBLE_DEVICES=0,1,2,3 accelerate launch --multi_gpu --num_processes 4 \
  train_direction_lora.py --model-dir "$MODEL_DIR" \
  --cache-dir "$CACHE" --output-dir "$RUN" \
  --lora-rank 32 --lora-alpha 32 --learning-rate 1e-4 \
  --encoder-learning-rate 1e-3 --encoder-weight-decay 0.0 \
  --num-epochs 5 --save-steps 500 --seed 45

python scripts/evaluate_direction.py \
  --model-dir "$MODEL_DIR" --metadata-path "$TEST_META" \
  --lora "$RUN/lora-final.safetensors" \
  --direction-encoder "$RUN/direction_encoder-final.safetensors" \
  --height 512 --width 512 --steps 25 --output-dir outputs/eval_ds_codex

python inference.py --model-dir "$MODEL_DIR" \
  --lora "$RUN/lora-final.safetensors" \
  --direction-encoder "$RUN/direction_encoder-final.safetensors" \
  --direction '[{"freight train with containers": [[958, 232], [224, 736]]}]' \
  --edit-image ref.png --prompt "Generate the freight train layer." --output out.png
```

For CPU regression tests with tiny randomly initialized models, run
`OMP_NUM_THREADS=2 python -m unittest discover -s tests -v`.

### Historical geometry-only checkpoint and validation

The results below and in WORKLOG.md predate DS-Codex. Use the original code at
`35bdfbe` to run those encoder checkpoints.

Final checkpoints are in `outputs/direction_lora_v2/`:
- `lora-final.safetensors` / `direction_encoder-final.safetensors` are aliases of the selected
  `*-best.safetensors` checkpoint (`step-1000`). Step-1000 was chosen on validation samples because
  the epoch-2 endpoint overfit on some samples (e.g., blank output on test index 1); all
  step/epoch checkpoints (including `*-epoch-2.safetensors`) are retained.

On all 33 direction-labeled test samples (512×512, 25 steps, matched per-sample seeds; metrics
computed against GT RGBA composited on white):
- Baseline (no LoRA, no direction): MSE to GT `0.0656`, alpha IoU `0.427`,
  mean single-direction axis alignment `0.651`.
- Direction-conditioned LoRA + DirectionEncoder: MSE `0.0281`, alpha IoU `0.555`,
  axis alignment `0.730`.
- Reversed direction conditioning (`tail <-> head`): MSE `0.0315`, alpha IoU `0.508`; mean alpha
  IoU between correct and reversed outputs is `0.78`, dropping to `0.19` on direction-sensitive
  samples (e.g., index 48, multi-part human with arm/book/watering-can directions).
- Axis alignment is the absolute cosine between the alpha-mask PCA major axis and the provided
  direction vector, averaged over single-direction samples (n=22).
- At 1024×1024 on sample 48, LoRA improves MSE `0.0610 -> 0.0570` and alpha IoU
  `0.496 -> 0.624`, while reversed direction degrades to `0.508`.
- Comparison montages: `outputs/montage_best_a.png`, `outputs/montage_best_b.png`,
  `outputs/montage_best_sensitive.png`.

## Customization Points

- **Attention / Intervention Hooks (`qwen_image_21/dit.py`)**: Pass `controller_fn` and `controller_block` into `pipe(...)` or `pipe.predict_velocity(...)` to inject per-block `delta_hidden` edits or a FlexAttention `score_mod`.
- **Prompt Templates & Conditioning (`qwen_image_21/pipeline.py`)**: Edit `SYS_PROMPT`, `PROMPT_TEMPLATE_T2I`, `PROMPT_TEMPLATE_TI2I`, or `encode_prompt()`.
- **Noise Schedule (`qwen_image_21/scheduler.py`)**: Modify `calculate_shift()`, `set_timesteps()`, or `_compute_training_weights()`.
- **Training Loss (`qwen_image_21/pipeline.py`)**: Modify `compute_training_loss()` (e.g., per-channel weighting, alpha loss, timestep sampling).

