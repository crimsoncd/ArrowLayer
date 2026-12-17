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
│   ├── direction.py      # Direction metadata parsing, prompt text & DirectionEncoder
│   ├── pipeline.py       # QwenImage21Pipeline (inference + Flow-Matching SFT training loss)
│   └── dataset.py        # QwenImage21Dataset (.json / .jsonl / .csv, RGBA + edit_image)
├── inference.py          # Standalone CLI for T2I, Image Editing, and LoRA inference
├── train.py              # Standalone Accelerate training CLI (LoRA & full fine-tuning)
├── train_direction_lora.py # Direction-conditioned LoRA + DirectionEncoder training
├── scripts/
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

### 1. Direction Representation

Direction metadata follows the dataset format: a list of
`{name: [[tail_x, tail_y], [head_x, head_y]]}` entries in 0–1000 canvas coordinates
(`tail` = origin, `head` = tip; `[]` = explicitly no directional object).
`parse_directions()` normalizes this to a list of `(name, tail, head)` tuples.
`direction_to_tensors()` pads up to `K = MAX_DIRECTIONS = 8` entries into a
`[1, K, 4]` coordinate tensor (normalized to `[0, 1]`, columns `tx, ty, hx, hy`) and a
`[1, K]` boolean presence mask. Padding slots have zero coordinates and `mask = False`.
`direction=None` means "no direction conditioning at all" (backward-compatible baseline);
`direction=[]` is an explicit "no directed object" condition.

### 2. Three Complementary Conditioning Paths

The method adds three signals while keeping the pretrained DiT, VAE, and Qwen3-VL text encoder
frozen except for LoRA adapters and the new `DirectionEncoder`:

**(a) Prompt text augmentation (`augment_prompt_with_direction`)**
For every present direction, a suffix is appended to the user prompt:
```
Direction information (canvas coordinates normalized to 0-1000, tail = origin, head = tip; y increases downward):
- <name>: tail (tx, ty) -> head (hx, hy), pointing <8-way compass label>.
```
The compass label is computed from `atan2(hy - ty, hx - tx)` (right/down-right/down/.../up-right).
For empty `direction=[]`, the suffix explicitly states that the layer contains no directed object
or limb. The augmented prompt is encoded by the frozen Qwen3-VL text encoder during caching and
uses the identical text at inference.

**(b) Global direction tokens (`DirectionEncoder.token_encoder`)**
For each of the `K = 8` slots, a 45-dimensional per-direction feature vector is built from:
- raw normalized coordinates `(tx, ty, hx, hy)` (4 dims);
- sinusoidal Fourier features `sin/cos(2^i * pi * coord)` for `i = 0..3` over all 4 coordinates
  (4 coords × 4 frequencies × 2 = 32 dims);
- derived geometry (9 dims): `dx, dy`, center `(cx, cy)`, length, unit direction `(ux, uy)`,
  `sin(angle), cos(angle)`.

An MLP `45 -> 512 -> 512 (SiLU, LayerNorm) -> 4096` maps each slot to a hidden vector,
which is L2-normalized per token, scaled to per-token RMS `token_scale` (learnable, init `4.5`
to match post-`txt_in` prompt-token scale), and zeroed where `mask = False`.
These `[B, K, 4096]` tokens are injected **directly after the frozen `txt_in` projection** via
an explicit `direction_hidden_states` argument in `QwenImage21DiT.forward` — they bypass the
text projection and are concatenated to the projected text sequence before the transformer blocks.
The block-causal attention mask/RoPE treat them as prefix conditioning tokens: present tokens are
visible to target image tokens, padded slots are masked out via `direction_tokens_mask`, and
`edit_image_pad_mask` is zero-extended by `K` positions so sequence lengths stay aligned. This
keeps KV-cached inference unchanged because direction tokens live in the cached prefix.

**(c) Spatial per-target-token direction map (`DirectionEncoder.spatial_encoder`)**
For each target latent grid cell `(x, y)` (cell centers in `[0, 1]^2`, row-major order matching
`patchify(latents)`) and each direction slot `k`, 9 geometric features are computed:
relative position from tail `(rx, ry)`, normalized along-axis projection
`s = ((p - tail) · u) / L`, perpendicular distance to the axis, Euclidean distances to tail and
head, Gaussian endpoint proximity `exp(-d^2 / 2σ^2)` with `σ = 0.08` at tail and head, and a
Gaussian line-segment envelope `exp(-perp^2 / 2·0.09^2) * exp(-(s - 0.5)^2 / 2·0.55^2)`.
Features are multiplied by slot presence and concatenated with `K` presence flags, giving
`K × 10 = 80` dims per token. A shared MLP `80 -> 512 -> 512 -> 4096` produces a per-token
embedding; it is L2-normalized per token, scaled to RMS `spatial_scale` (learnable, init `0.25`,
≈15% of the target hidden-state RMS `~1.6` after `img_in`), and multiplied by the sample's
`has_direction` flag (exactly zero for `direction=[]`). This `[B, H_lat*W_lat, 4096]` tensor is
added to the **target** latent tokens immediately after `img_in` through the new
`token_condition` argument in `QwenImage21DiT.forward` (it does not touch edit-image prefix
tokens). The final linear layer of the spatial MLP is initialized with small random weights
(`std = 0.02`) rather than zeros so gradients flow to all layers from step 1.

Both branches live in `DirectionEncoder` (`qwen_image_21/direction.py`, ~4.79M trainable params,
kept in fp32 for stable small-module optimization).

### 3. Joint Flow-Matching Training

- **Model changes**: `QwenImage21DiT.forward` accepts `token_condition` (added to target tokens
  after `img_in`) and `direction_hidden_states` (concatenated after `txt_in`);
  `QwenImage21Pipeline.predict_velocity()` extends `prompt_embeds_mask`/`edit_image_pad_mask` by
  `K` positions and routes both tensors to the DiT. `compute_training_loss()` /
  `compute_training_loss_from_conditioning()` accept `direction`.
- **LoRA**: rank `32`, alpha `32`, injected into all 224 auto-detected block Linear layers
  (`q/k/v/out`, SwiGLU `proj/gate/out` across 32 blocks; 83.9M trainable params). Base DiT weights
  are frozen.
- **Loss**: standard conditional Flow Matching on the target RGBA latent:
  sample timestep from the shifted 1000-step scheduler, add noise
  `x_t = (1 - σ) x_0 + σ ε`, target velocity `v = ε - x_0`, predict velocity with the DiT and
  minimize MSE weighted by `scheduler.training_weight(t)`. No auxiliary direction loss is used.
- **Frozen-feature caching**: `scripts/prepare_direction_cache.py` runs the frozen VAE and
  Qwen3-VL text encoder once under `torch.no_grad()` at 512×512, saving per-sample target/edit
  latents `[64, 32, 32]`, augmented-prompt embeddings `[L, 4096]`, `edit_image_pad_mask`,
  direction coordinates and mask. Training then only loads the DiT and `DirectionEncoder`.
- **Optimization**: 4-GPU DDP (`accelerate launch --multi_gpu --num_processes 4`), per-GPU batch 1,
  bf16 DiT, fp32 encoder, gradient checkpointing enabled, gradient clipping `1.0`, AdamW
  `lr = 1e-4` for LoRA (`weight_decay = 1e-2`) and `lr = 1e-3` for the encoder
  (`weight_decay = 0.0`), 3 epochs over all 2,982 training layers (2,096 with directions).
  The released run warm-started LoRA from an initial epoch-0 checkpoint
  (`outputs/direction_lora_r32/lora-epoch-0.safetensors`) and trained a fresh DirectionEncoder with
  the final two-path conditioning design; checkpoints are written every 500 steps and per epoch.

### 4. Inference

```bash
/remote-home/Zhangkaile/miniconda3/envs/JoyNew/bin/python inference.py \
  --model-dir /remote-home/Zhangkaile/models/Qwen-Image-2.1 \
  --lora outputs/direction_lora_v2/lora-final.safetensors \
  --direction-encoder outputs/direction_lora_v2/direction_encoder-final.safetensors \
  --direction '[{"freight train with containers": [[958, 232], [224, 736]]}]' \
  --edit-image ref.png --prompt "..." --width 1024 --height 1024 --output out.png
```
`--direction` accepts either a JSON string or a path to a JSON file in the dataset direction
format. In Python, pass `direction=<list>` to `QwenImage21Pipeline.__call__(...)`; the same prompt
augmentation, token injection, spatial map (computed at the actual latent resolution), and KV cache
are used. `direction=None` reproduces baseline behavior.

### Cache, Train and Evaluate

```bash
# 1) Precompute VAE latents and text embeddings (once)
PYTHONPATH=. /remote-home/Zhangkaile/miniconda3/envs/JoyNew/bin/python \
  scripts/prepare_direction_cache.py \
  --metadata-path /path/to/metadata_direction.json \
  --output-dir outputs/cache_512 --height 512 --width 512

# 2) Train direction LoRA + DirectionEncoder (multi-GPU)
CUDA_VISIBLE_DEVICES=0,1,2,3 PYTHONPATH=. \
/remote-home/Zhangkaile/miniconda3/envs/JoyNew/bin/accelerate launch --multi_gpu --num_processes 4 \
  train_direction_lora.py \
  --cache-dir outputs/cache_512 --output-dir outputs/direction_lora_v2 \
  --lora-rank 32 --lora-alpha 32 \
  --learning-rate 1e-4 --encoder-learning-rate 1e-3 --encoder-weight-decay 0.0 \
  --num-epochs 3 --save-steps 500

# 3) Generate test samples (add --reverse-direction to sanity-check control)
PYTHONPATH=. /remote-home/Zhangkaile/miniconda3/envs/JoyNew/bin/python \
  scripts/evaluate_direction.py \
  --metadata-path /path/to/test/metadata_direction.json \
  --lora outputs/direction_lora_v2/lora-final.safetensors \
  --direction-encoder outputs/direction_lora_v2/direction_encoder-final.safetensors \
  --output-dir outputs/eval_direction --limit 10
```

### Trained Checkpoint and Validation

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

