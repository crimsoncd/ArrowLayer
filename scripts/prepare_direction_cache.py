#!/usr/bin/env python3
"""Precompute VAE latents and text embeddings for direction-conditioned training."""

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qwen_image_21.mixed import conditions_for_task, dropout_combinations, limit_by_task, read_metadata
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
    parser.add_argument("--metadata-path", nargs="+", action="extend", required=True,
                        help="One or more JSON files. Relative image paths use each JSON's directory.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--edit-only", action="store_true", help="Skip rows without reference images.")
    parser.add_argument("--cache-dropout", action="store_true",
                        help="Encode all combinations of missing reference, prompt and direction.")
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    limits = parser.add_mutually_exclusive_group()
    limits.add_argument("--limit", type=int, default=None)
    limits.add_argument("--limit-per-task", type=int, help="Cap each task before sharding.")
    parser.add_argument("--save-every", type=int, default=200, help="Samples per cache part (0: one file per shard).")
    return parser.parse_args()


def cache_prompts(pipe, prompt, direction, prepared_edits, task, cache_dropout):
    # Qwen3-VL sees the references and direction suffix together with the user
    # prompt. Masking tokens after encoding would leave them in other hidden states.
    def encode(dropped):
        text = augment_prompt_with_direction(
            "" if "prompt" in dropped else prompt,
            None if "direction" in dropped else direction,
        )
        refs = None if "reference" in dropped else prepared_edits
        embeds, mask, image_mask = pipe.encode_prompt(text, refs)
        return {
            "prompt_embeds": embeds[0].detach().to(torch.bfloat16).cpu(),
            "prompt_embeds_mask": None if mask is None else mask[0].detach().cpu(),
            "edit_image_pad_mask": image_mask[0].detach().cpu(),
        }

    result = encode(())
    if cache_dropout:
        result["dropout_prompts"] = {
            dropped: encode(dropped) for dropped in dropout_combinations(conditions_for_task(task))
        }
    return result


@torch.no_grad()
def main() -> None:
    args = parse_args()
    args.height, args.width = QwenImage21Pipeline.align_size(args.height, args.width)
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError("Expected 0 <= --shard-index < --num-shards")
    if args.save_every < 0 or (args.limit is not None and args.limit < 1):
        raise ValueError("--save-every must be nonnegative and --limit must be positive")
    metadata = read_metadata(args.metadata_path)
    selected = [i for i, row in enumerate(metadata) if not args.edit_only or row["task"] == "edit"]
    if not selected:
        raise ValueError("--edit-only requires at least one row with edit_image")
    selected = limit_by_task(selected, metadata, args.limit_per_task)
    indices = selected[args.shard_index::args.num_shards][:args.limit]
    if not indices:
        raise ValueError("Empty shard. Reduce --num-shards.")
    counts = Counter(metadata[i]["task"] for i in indices)
    print(f"Cache shard {args.shard_index}/{args.num_shards}: {dict(counts)}", flush=True)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    prefix = f"shard-{args.shard_index:02d}-of-{args.num_shards:02d}"
    if any(not path.match(f"shard-*-of-{args.num_shards:02d}-part-*.pt") for path in output.glob("*.pt")):
        raise ValueError(f"Incompatible files in {output}. Use a fresh cache directory.")
    if any(output.glob(f"{prefix}*.pt")):
        raise FileExistsError(f"{output}/{prefix} already exists. Use a fresh cache directory.")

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
    marker = output / f"{prefix}.incomplete"
    marker.touch(exist_ok=False)
    items: list[dict] = []
    name_cache: dict[str, torch.Tensor] = {}
    start = time.perf_counter()
    progress = tqdm(indices, desc=f"shard {args.shard_index}/{args.num_shards}")
    for position, index in enumerate(progress, start=1):
        entry = metadata[index]
        direction = entry.get("direction") or []

        with Image.open(entry["image"]) as image:
            target_image, direction = fit_direction_canvas(image, direction, args.height, args.width)
        edit_images = []
        for path in entry["edit_image"]:
            with Image.open(path) as image:
                edit_images.append(fit_direction_canvas(image, [], args.height, args.width)[0])
        edit_images = edit_images or None

        prepared_edits, edit_latents = pipe.encode_edit_images(
            edit_images, height=args.height, width=args.width
        )
        prompts = cache_prompts(
            pipe, entry.get("prompt") or "", direction, prepared_edits, entry["task"], args.cache_dropout
        )
        target_latents = pipe.encode_image(target_image)
        coords, dir_mask = direction_to_tensors(direction, max_directions=MAX_DIRECTIONS)

        names = pipe.encode_direction_names(direction, name_cache=name_cache)
        items.append(
            {
                "index": index,
                "task": entry["task"],
                "source_metadata": entry["source_metadata"],
                "source_index": entry["source_index"],
                "direction_cache_version": DIRECTION_CACHE_VERSION,
                "direction_names": names[0].to(torch.bfloat16).cpu(),
                "target_latents": target_latents[0].detach().to(torch.bfloat16).cpu(),
                "edit_latents": [
                    latent[0].detach().to(torch.bfloat16).cpu() for latent in (edit_latents or [])
                ],
                **prompts,
                "direction_coords": coords[0].cpu(),
                "direction_mask": dir_mask[0].cpu(),
                "has_direction": bool(dir_mask.any().item()),
            }
        )

        if len(items) == args.save_every or position == len(indices):
            path = output / f"{prefix}-part-{position:08d}.pt"
            torch.save(items, path)
            items.clear()

    marker.unlink()
    elapsed = time.perf_counter() - start
    print(f"Saved {len(indices)} items to {output}/{prefix} in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
