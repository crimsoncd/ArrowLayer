#!/usr/bin/env python3
"""Generate test-set layers with direction conditioning and render comparison overlays."""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qwen_image_21.mixed import limit_by_task, read_metadata
from qwen_image_21 import QwenImage21Pipeline, fit_direction_canvas, parse_directions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate and inspect test layers.")
    parser.add_argument("--model-dir", default="/remote-home/Zhangkaile/models/Qwen-Image-2.1")
    parser.add_argument("--metadata-path", nargs="+", action="extend", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--lora", default=None)
    parser.add_argument("--lora-alpha", type=float, default=1.0)
    parser.add_argument("--direction-encoder", default=None)
    parser.add_argument("--indices", default=None, help="Comma-separated metadata indices.")
    limits = parser.add_mutually_exclusive_group()
    limits.add_argument("--limit", type=int, default=None)
    limits.add_argument("--limit-per-task", type=int, help="Cap generation and edit samples separately.")
    parser.add_argument("--only-with-direction", action="store_true")
    parser.add_argument(
        "--use-direction",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--reverse-direction",
        action="store_true",
        help="Swap tail and head when conditioning (sanity check for direction control).",
    )
    parser.add_argument("--height", type=int, default=768)
    parser.add_argument("--width", type=int, default=768)
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-flex-attention", action="store_true")
    parser.add_argument("--no-kv-cache", action="store_true")
    return parser.parse_args()


def composite_white(image: Image.Image) -> Image.Image:
    rgba = image.convert("RGBA")
    canvas = Image.new("RGB", rgba.size, (255, 255, 255))
    canvas.paste(rgba, mask=rgba.getchannel("A"))
    return canvas


def alpha_axis_alignment(image: Image.Image, direction) -> float | None:
    entries = parse_directions(direction)
    if len(entries) != 1:
        return None
    _, (tx, ty), (hx, hy) = entries[0]
    dx, dy = hx - tx, hy - ty
    norm = float(np.hypot(dx, dy))
    if norm < 1e-6:
        return None
    alpha = np.asarray(image.convert("RGBA"), dtype=np.float32)[:, :, 3] / 255.0
    ys, xs = np.nonzero(alpha > 0.1)
    if len(xs) < 32:
        return None
    weights = alpha[ys, xs]
    width, height = image.size
    x = xs.astype(np.float32) / width
    y = ys.astype(np.float32) / height
    weight_sum = weights.sum()
    cx = float((weights * x).sum() / weight_sum)
    cy = float((weights * y).sum() / weight_sum)
    cov = np.array(
        [
            [
                float((weights * (x - cx) ** 2).sum() / weight_sum),
                float((weights * (x - cx) * (y - cy)).sum() / weight_sum),
            ],
            [
                float((weights * (x - cx) * (y - cy)).sum() / weight_sum),
                float((weights * (y - cy) ** 2).sum() / weight_sum),
            ],
        ],
        dtype=np.float64,
    )
    eigvals, eigvecs = np.linalg.eigh(cov)
    major = eigvecs[:, int(np.argmax(eigvals))]
    alignment = abs(float(major[0] * dx + major[1] * dy) / norm)
    return alignment


def alpha_iou(image: Image.Image, reference: Image.Image) -> float:
    a = np.asarray(image.convert("RGBA"))[:, :, 3] > 127
    b = np.asarray(reference.convert("RGBA"))[:, :, 3] > 127
    union = int(np.logical_or(a, b).sum())
    if union == 0:
        return 1.0
    return float(np.logical_and(a, b).sum()) / union


def draw_directions(image: Image.Image, direction) -> Image.Image:
    canvas = composite_white(image)
    draw = ImageDraw.Draw(canvas)
    width, height = canvas.size
    colors = [(230, 25, 25), (25, 170, 25), (25, 25, 230), (210, 25, 200)]
    entries = parse_directions(direction)
    for index, (name, (tx, ty), (hx, hy)) in enumerate(entries):
        color = colors[index % len(colors)]
        tail = (tx / 1000.0 * width, ty / 1000.0 * height)
        head = (hx / 1000.0 * width, hy / 1000.0 * height)
        draw.line([tail, head], fill=color, width=max(2, width // 128))
        radius = max(4, width // 96)
        draw.ellipse(
            [tail[0] - radius, tail[1] - radius, tail[0] + radius, tail[1] + radius],
            fill=(255, 220, 0),
        )
        draw.ellipse(
            [head[0] - radius, head[1] - radius, head[0] + radius, head[1] + radius],
            fill=color,
        )
    return canvas


def write_task_metrics(output_dir, summary, metrics):
    groups = {}
    for task in ("generation", "edit"):
        rows = [row for row in summary if row["task"] == task]
        if not rows:
            continue
        result = {"samples": len(rows)}
        for metric in metrics:
            values = [row[metric] for row in rows if row[metric] is not None]
            result[metric] = sum(values) / len(values) if values else None
        groups[task] = result
        print(f"{task}: {result}")
    with open(os.path.join(output_dir, "summary_by_task.json"), "w", encoding="utf-8") as handle:
        json.dump(groups, handle, indent=2)


def main() -> None:
    args = parse_args()
    args.height, args.width = QwenImage21Pipeline.align_size(args.height, args.width)
    os.makedirs(args.output_dir, exist_ok=True)
    metadata = read_metadata(args.metadata_path)

    if args.indices is not None:
        indices = [int(part) for part in args.indices.split(",") if part.strip()]
    else:
        indices = list(range(len(metadata)))
        if args.only_with_direction:
            indices = [index for index in indices if metadata[index].get("direction")]
        if args.limit is not None:
            indices = indices[: args.limit]

    indices = limit_by_task(indices, metadata, args.limit_per_task)
    if not indices:
        raise ValueError("No evaluation samples matched the selection")
    pipe = QwenImage21Pipeline.from_pretrained(
        model_dir=args.model_dir,
        device=args.device,
        torch_dtype=torch.bfloat16,
        direction_encoder_path=args.direction_encoder,
    )
    if args.lora is not None:
        pipe.load_lora(args.lora, alpha=args.lora_alpha)

    summary = []
    for index in indices:
        entry = metadata[index]
        with Image.open(entry["image"]) as gt_raw:
            gt_image, direction = fit_direction_canvas(
                gt_raw, entry.get("direction") or [], args.height, args.width
            )
        if args.reverse_direction and direction:
            direction = [
                {name: [pair[1], pair[0]] for name, pair in item.items()}
                for item in direction
            ]
        edit_images = []
        for path in entry["edit_image"]:
            with Image.open(path) as image:
                edit_images.append(fit_direction_canvas(image, [], args.height, args.width)[0])
        seed = args.seed + index
        image = pipe(
            prompt=entry.get("prompt", "") or "",
            edit_image=edit_images,
            height=args.height,
            width=args.width,
            seed=seed,
            num_inference_steps=args.steps,
            use_kv_cache=not args.no_kv_cache,
            use_flex_attention=not args.no_flex_attention,
            direction=direction if args.use_direction else None,
            show_progress=False,
        )
        image_path = os.path.join(args.output_dir, f"sample_{index:04d}.png")
        image.save(image_path)

        gt_path = os.path.join(args.output_dir, f"gt_{index:04d}_vis.png")
        draw_directions(gt_image, direction).save(gt_path)
        pred_vis_path = os.path.join(args.output_dir, f"sample_{index:04d}_vis.png")
        draw_directions(image, direction).save(pred_vis_path)

        pred_arr = np.asarray(composite_white(image), dtype=np.float32) / 255.0
        gt_arr = np.asarray(composite_white(gt_image), dtype=np.float32) / 255.0
        mse = float(np.mean((pred_arr - gt_arr) ** 2))
        alignment = alpha_axis_alignment(image, direction)
        iou = alpha_iou(image, gt_image)
        summary.append(
            {
                "index": index,
                **{key: entry[key] for key in ("task", "source_metadata", "source_index")},
                "has_direction": bool(direction),
                "num_directions": len(direction),
                "mse_to_gt": mse,
                "alpha_iou": iou,
                "alpha_axis_alignment": alignment,
                "image": image_path,
                "vis": pred_vis_path,
            }
        )
        alignment_text = "n/a" if alignment is None else f"{alignment:.3f}"
        print(
            f"[{index}] dirs={len(direction)} mse_to_gt={mse:.4f} alpha_iou={iou:.3f} "
            f"axis_align={alignment_text} -> {image_path}",
            flush=True,
        )

    with open(os.path.join(args.output_dir, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    write_task_metrics(args.output_dir, summary, ["mse_to_gt", "alpha_iou", "alpha_axis_alignment"])
    print(f"Saved {len(summary)} samples to {args.output_dir}")


if __name__ == "__main__":
    main()
