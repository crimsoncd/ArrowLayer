#!/usr/bin/env python3
"""Precompute VAE latents and text embeddings for direction-conditioned training."""

import argparse
import json
import os
import time
import sys

import torch
from PIL import Image
from tqdm import tqdm

# Add /remote-home/Zhangkaile/dev/Normal2/Arrow/DS/qwen_image_21 to path
sys.path.append("/remote-home/Zhangkaile/dev/Normal2/Arrow/DS")

from qwen_image_21.direction import DIRECTION_CACHE_VERSION
from qwen_image_21 import (
    MAX_DIRECTIONS,
    QwenImage21Pipeline,
    augment_prompt_with_direction,
    fit_direction_canvas,
    direction_to_tensors,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cache Qwen-Image-2.1 training tensors.")
    parser.add_argument("--model-dir", default="/remote-home/Zhangkaile/models/Qwen-Image-2.1")
    parser.add_argument("--metadata-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--save-every", type=int, default=200)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.height, args.width = QwenImage21Pipeline.align_size(args.height, args.width)
    os.makedirs(args.output_dir, exist_ok=True)

    with open(args.metadata_path, "r", encoding="utf-8") as handle:
        metadata = json.load(handle)

    pipe = QwenImage21Pipeline.from_pretrained(
        model_dir=args.model_dir,
        device=args.device,
        torch_dtype=torch.bfloat16,
        load_dit=False,
        load_vae=True,
        load_text_encoder=True,
    )
    pipe.vae.eval().requires_grad_(False)
    pipe.text_encoder.eval().requires_grad_(False)
    torch.set_grad_enabled(False)

    indices = list(range(args.shard_index, len(metadata), args.num_shards))
    if args.limit is not None:
        indices = indices[: args.limit]
    output_path = os.path.join(
        args.output_dir, f"shard-{args.shard_index:02d}-of-{args.num_shards:02d}.pt"
    )

    items: list[dict] = []
    name_cache: dict[str, torch.Tensor] = {}
    start = time.perf_counter()
    progress = tqdm(indices, desc=f"shard {args.shard_index}/{args.num_shards}")
    for index in progress:
        entry = metadata[index]
        direction = entry.get("direction") or []

        with Image.open(entry["image"]) as image:
            target_image, direction = fit_direction_canvas(image, direction, args.height, args.width)
        raw_edit_paths = entry.get("edit_image") or []
        if isinstance(raw_edit_paths, str):
            raw_edit_paths = [raw_edit_paths]
        edit_images = []
        for path in raw_edit_paths:
            with Image.open(path) as image:
                edit_images.append(fit_direction_canvas(image, [], args.height, args.width)[0])
        edit_images = edit_images or None

        prepared_edits, edit_latents = pipe.encode_edit_images(
            edit_images, height=args.height, width=args.width
        )
        prompt = augment_prompt_with_direction(entry.get("prompt", "") or "", direction)
        prompt_embeds, prompt_embeds_mask, edit_image_pad_mask = pipe.encode_prompt(
            prompt, prepared_edits
        )
        target_latents = pipe.encode_image(target_image)
        coords, dir_mask = direction_to_tensors(direction, max_directions=MAX_DIRECTIONS)

        names = pipe.encode_direction_names(direction, name_cache=name_cache)
        items.append(
            {
                "index": index,
                "direction_cache_version": DIRECTION_CACHE_VERSION,
                "direction_names": names[0].to(torch.bfloat16).cpu(),
                "target_latents": target_latents[0].detach().to(torch.bfloat16).cpu(),
                "edit_latents": [
                    latent[0].detach().to(torch.bfloat16).cpu() for latent in (edit_latents or [])
                ],
                "prompt_embeds": prompt_embeds[0].detach().to(torch.bfloat16).cpu(),
                "prompt_embeds_mask": (
                    None if prompt_embeds_mask is None else prompt_embeds_mask[0].detach().cpu()
                ),
                "edit_image_pad_mask": edit_image_pad_mask[0].detach().cpu(),
                "direction_coords": coords[0].cpu(),
                "direction_mask": dir_mask[0].cpu(),
                "has_direction": bool(dir_mask.any().item()),
            }
        )

        if args.save_every and len(items) % args.save_every == 0:
            torch.save(items, output_path)

    torch.save(items, output_path)
    elapsed = time.perf_counter() - start
    print(
        f"Saved {len(items)} items -> {output_path} | {elapsed:.1f}s "
        f"({elapsed / max(len(items), 1):.2f}s/item)"
    )


if __name__ == "__main__":
    main()
