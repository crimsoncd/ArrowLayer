# Worklog: Direction-Conditioned Layer Generation on Qwen-Image-2.1

## Goal
Generate RGBA layer images conditioned on direction metadata
(`[{"name": [[tail_x, tail_y], [head_x, head_y]]}]`, coordinates normalized 0–1000),
using the local Qwen-Image-2.1 inference/training codebase and the
`metadata_direction.json` train/test sets.

## Method
Added direction conditioning in `qwen_image_21/direction.py` and wired it through
`qwen_image_21/dit.py`, `qwen_image_21/pipeline.py`, and `qwen_image_21/dataset.py`.

1. **Direction representation** — `parse_directions()` / `direction_to_tensors()` pad up to
   `K = 8` directions into `[1, K, 4]` coordinates in `[0, 1]` plus a `[1, K]` presence mask.
   `direction=None` = no conditioning; `direction=[]` = explicit no-direction condition.
2. **Prompt text augmentation** — `augment_prompt_with_direction()` appends normalized
   tail/head coordinates and an 8-way compass label per direction (or an explicit
   "no directed object" sentence for empty lists).
3. **Global direction tokens** — a trainable `DirectionEncoder` encodes each slot's 45-d
   geometric/Fourier feature vector via `45 -> 512 -> 512 -> 4096` MLP, normalizes per token
   to RMS `token_scale` (init 4.5), masks padding, and injects the tokens directly after the
   frozen `txt_in` projection as `direction_hidden_states` in the DiT sequence.
4. **Spatial direction map** — for each target latent token and direction slot, 9 geometric
   features (relative tail coordinates, axis projection, perpendicular distance, endpoint
   distances, endpoint/line Gaussian envelopes) plus K presence flags (80-d total) are mapped
   via `80 -> 512 -> 512 -> 4096` MLP, normalized to RMS `spatial_scale` (init 0.25), zeroed
   when no direction is present, and added to target latent tokens after `img_in`
   (`token_condition`).
5. **Training** — frozen VAE and Qwen3-VL text encoder features were cached at 512×512
   (`scripts/prepare_direction_cache.py`); trained LoRA rank 32 / alpha 32 on 224 DiT block
   Linear layers plus the ~4.79M-parameter `DirectionEncoder` jointly with the standard weighted
   Flow-Matching MSE loss. Optimizer: AdamW, LoRA lr `1e-4` (wd `1e-2`), encoder lr `1e-3`
   (wd `0.0`), grad clip `1.0`, gradient checkpointing, bf16 DiT / fp32 encoder, 4-GPU DDP.

## Training Run (5 epochs)
- Command: `accelerate launch --multi_gpu --num_processes 4 train_direction_lora.py`
  with `--cache-dir outputs/cache_512 --output-dir outputs/direction_lora_5ep
  --lora-rank 32 --lora-alpha 32 --learning-rate 1e-4 --encoder-learning-rate 1e-3
  --encoder-weight-decay 0.0 --weight-decay 1e-2 --max-grad-norm 1.0 --num-epochs 5
  --save-steps 500 --seed 45`.
- Data: 2,982 cached training layers (2,096 with direction), 746 steps/epoch per rank,
  3,730 steps total; completed successfully.
- Artifacts: `outputs/direction_lora_5ep/lora-final.safetensors` (identical to
  `lora-epoch-4.safetensors`) and `outputs/direction_lora_5ep/direction_encoder-final.safetensors`;
  step checkpoints every 500 steps and per-epoch checkpoints retained.

## Test Evaluation (all 52 entries, 10 cases)
Evaluated with `scripts/evaluate_direction.py` at 512×512, 25 steps, matched per-sample seeds
(`seed = 0 + metadata_index`). Outputs saved under:
- `outputs/eval_5ep_final_all/` — trained final checkpoint (52 `sample_XXXX.png` + `_vis` overlays + `summary.json`)
- `outputs/eval_5ep_baseline_all/` — baseline (`--no-use-direction`, no LoRA/encoder)
- `outputs/eval_5ep_rev_all/` — reversed-direction sanity check (`--reverse-direction`)

All 52 outputs generated; no missing or blank/near-blank outputs.

### Metrics (mean over samples; lower MSE, higher IoU/alignment better)
| Split | Model | MSE to GT | Alpha IoU | Mean axis alignment |
| --- | --- | ---: | ---: | ---: |
| All (n=52) | Baseline | 0.0621 | 0.452 | 0.651 |
| All (n=52) | Trained | 0.0193 | 0.643 | 0.705 |
| Direction-labeled (n=33) | Baseline | 0.0656 | 0.427 | 0.651 |
| Direction-labeled (n=33) | Trained | 0.0265 | 0.571 | 0.705 |
| Direction-labeled (n=33) | Reversed condition | 0.0301 | 0.531 | 0.712 |
| Empty-direction (n=19) | Baseline | 0.0561 | 0.496 | — |
| Empty-direction (n=19) | Trained | 0.0069 | 0.769 | — |

- Correct-vs-reversed output alpha IoU: mean `0.766` on the 33 direction-labeled samples
  (minimum `0.302`), confirming conditioning sensitivity.
- Per-case MSE improved over baseline on all 10 cases (cases 0001–0010; e.g., case 0010
  MSE `0.0079` vs `0.0646`, alpha IoU `0.616` vs `0.260`).
- Earlier qualitative montages for direction-conditioned v2 conditioning:
  `outputs/montage_best_sensitive.png` (and `montage_best_a.png`, `montage_best_b.png`).

## Usage
Inference with direction:
```bash
/remote-home/Zhangkaile/miniconda3/envs/JoyNew/bin/python inference.py \
  --lora outputs/direction_lora_5ep/lora-final.safetensors \
  --direction-encoder outputs/direction_lora_5ep/direction_encoder-final.safetensors \
  --direction '[{"freight train with containers": [[958, 232], [224, 736]]}]' \
  --edit-image ref.png --prompt "..." --width 1024 --height 1024 --output out.png
```
README contains the full method description, cache/train/evaluate commands, and inference usage.
