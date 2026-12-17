#!/usr/bin/env python3
"""Standalone inference CLI for Qwen-Image-2.1 (RGBA Text-to-Image & Image Editing)."""

import argparse
import json
import os
import time

import torch
from PIL import Image

from qwen_image_21 import QwenImage21Pipeline


DTYPE_MAP = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp32": torch.float32,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run standalone Qwen-Image-2.1 inference.")
    parser.add_argument(
        "--model-dir",
        default="/remote-home/Zhangkaile/models/Qwen-Image-2.1",
        help="Path to the local Qwen-Image-2.1 model directory.",
    )
    parser.add_argument(
        "--prompt",
        default=" ",
        help="Positive text prompt.",
    )
    parser.add_argument(
        "--negative-prompt",
        default=" ",
        help="Negative text prompt (used when --cfg-scale != 1.0).",
    )
    parser.add_argument(
        "--cfg-scale",
        type=float,
        default=1.0,
        help="Classifier-free guidance scale (default: 1.0).",
    )
    parser.add_argument(
        "--edit-image",
        nargs="+",
        default=None,
        help="Optional reference/edit image path(s) for image-editing mode.",
    )
    parser.add_argument(
        "--lora",
        default=None,
        help="Optional LoRA checkpoint (.safetensors) to fuse into the DiT.",
    )
    parser.add_argument(
        "--lora-alpha",
        type=float,
        default=1.0,
        help="LoRA scaling factor when fusing --lora (default: 1.0).",
    )
    parser.add_argument(
        "--direction-encoder",
        default=None,
        help="Optional direction encoder checkpoint (.safetensors) for direction-conditioned generation.",
    )
    parser.add_argument(
        "--direction",
        default=None,
        help="Direction metadata as a JSON string or a path to a JSON file "
        "(list of {name: [[tail_x, tail_y], [head_x, head_y]]} in 0-1000 canvas coordinates).",
    )
    parser.add_argument("--height", type=int, default=1024, help="Output height (aligned up to 32).")
    parser.add_argument("--width", type=int, default=1024, help="Output width (aligned up to 32).")
    parser.add_argument("--steps", type=int, default=40, help="Number of denoising steps.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed (pass -1 for non-deterministic).")
    parser.add_argument("--output", default="output.png", help="Output image path (.png preserves alpha).")
    parser.add_argument("--device", default="cuda", help="Target compute device (e.g. cuda, cuda:0, cpu).")
    parser.add_argument(
        "--dtype",
        choices=tuple(DTYPE_MAP.keys()),
        default="bf16",
        help="Model computation dtype (default: bf16).",
    )
    parser.add_argument("--no-kv-cache", action="store_true", help="Disable block-causal prefix KV cache.")
    parser.add_argument(
        "--no-flex-attention",
        action="store_true",
        help="Use per-segment PyTorch SDPA instead of FlexAttention during prefill.",
    )
    parser.add_argument(
        "--cpu-offload",
        action="store_true",
        help="Keep inactive models on CPU and move only the active model to --device.",
    )
    parser.add_argument("--tiled", action="store_true", help="Enable tiled VAE encoding/decoding.")
    parser.add_argument("--tile-size", type=int, default=256, help="VAE tile size when --tiled is set.")
    parser.add_argument("--tile-stride", type=int, default=192, help="VAE tile stride when --tiled is set.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dtype = DTYPE_MAP[args.dtype]
    seed = None if args.seed < 0 else args.seed

    t0 = time.perf_counter()
    pipe = QwenImage21Pipeline.from_pretrained(
        model_dir=args.model_dir,
        device=args.device,
        torch_dtype=dtype,
        cpu_offload=args.cpu_offload,
        direction_encoder_path=args.direction_encoder,
    )
    if args.lora is not None:
        pipe.load_lora(args.lora, alpha=args.lora_alpha)
    load_time = time.perf_counter() - t0

    direction = None
    if args.direction is not None:
        if os.path.isfile(args.direction):
            with open(args.direction, "r", encoding="utf-8") as handle:
                direction = json.load(handle)
        else:
            direction = json.loads(args.direction)

    edit_images = None
    if args.edit_image:
        edit_images = [Image.open(path) for path in args.edit_image]

    t1 = time.perf_counter()
    image = pipe(
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        cfg_scale=args.cfg_scale,
        edit_image=edit_images,
        height=args.height,
        width=args.width,
        seed=seed,
        num_inference_steps=args.steps,
        use_kv_cache=not args.no_kv_cache,
        use_flex_attention=not args.no_flex_attention,
        tiled=args.tiled,
        tile_size=args.tile_size,
        tile_stride=args.tile_stride,
        direction=direction,
    )
    infer_time = time.perf_counter() - t1

    out_dir = os.path.dirname(os.path.abspath(args.output))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    image.save(args.output)

    print(
        f"Saved {args.output} | size={image.size} mode={image.mode} | "
        f"load={load_time:.2f}s infer={infer_time:.2f}s"
    )


if __name__ == "__main__":
    main()

