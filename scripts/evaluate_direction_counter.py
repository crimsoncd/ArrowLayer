#!/usr/bin/env python3
"""Generate same-seed correct vs. reversed direction pairs and labelled rows."""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qwen_image_21.mixed import limit_by_task, read_metadata
from qwen_image_21 import QwenImage21Pipeline, fit_direction_canvas, parse_directions

from scripts.evaluate_direction import alpha_axis_alignment, alpha_iou, composite_white, write_task_metrics

_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
)
_COLORS = [(230, 25, 25), (25, 170, 25), (25, 25, 230), (210, 25, 200)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Counterfactual direction evaluation.")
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
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-flex-attention", action="store_true")
    parser.add_argument("--no-kv-cache", action="store_true")
    parser.add_argument("--cell", type=int, default=384, help="Row cell size in pixels.")
    return parser.parse_args()


def load_font(size: int):
    for path in _FONT_CANDIDATES:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def draw_labelled_directions(image: Image.Image, direction) -> Image.Image:
    canvas = composite_white(image.convert("RGBA"))
    draw = ImageDraw.Draw(canvas)
    width, height = canvas.size
    font = load_font(max(12, width // 28))
    for index, (name, (tx, ty), (hx, hy)) in enumerate(parse_directions(direction)):
        color = _COLORS[index % len(_COLORS)]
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
        left, top, right, bottom = draw.textbbox((0, 0), name, font=font)
        text_w, text_h = right - left, bottom - top
        x = min(max(4.0, tail[0] + radius + 4), width - text_w - 6)
        y = min(max(4.0, tail[1] + radius + 4), height - text_h - 6)
        draw.rectangle([x - 2, y - 2, x + text_w + 2, y + text_h + 2], fill=(255, 255, 255))
        draw.text((x, y), name, fill=color, font=font)
    return canvas


def reverse_direction(direction):
    return [
        {name: [pair[1], pair[0]] for name, pair in item.items()}
        for item in direction
    ]


def build_row(index: int, cell_images: list[Image.Image], labels: list[str], cell: int) -> Image.Image:
    header = max(26, cell // 14)
    font = load_font(max(12, header - 8))
    row = Image.new("RGB", (cell * len(cell_images), cell + header), (255, 255, 255))
    draw = ImageDraw.Draw(row)
    for column, (image, label) in enumerate(zip(cell_images, labels)):
        x = column * cell
        row.paste(
            image.convert("RGB").resize((cell, cell), Image.Resampling.LANCZOS),
            (x, header),
        )
        draw.text((x + 6, 4), label, fill=(0, 0, 0), font=font)
    return row


def main() -> None:
    args = parse_args()
    args.height, args.width = QwenImage21Pipeline.align_size(args.height, args.width)
    os.makedirs(args.output_dir, exist_ok=True)
    metadata = read_metadata(args.metadata_path)

    if args.indices is not None:
        indices = [int(part) for part in args.indices.split(",") if part.strip()]
    else:
        indices = [
            index
            for index, entry in enumerate(metadata)
            if entry.get("direction")
        ]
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
    rows = []
    for index in indices:
        entry = metadata[index]
        with Image.open(entry["image"]) as gt_raw:
            gt_image, direction = fit_direction_canvas(gt_raw, entry["direction"], args.height, args.width)
        counter_direction = reverse_direction(direction)

        edit_images = []
        for path in entry["edit_image"]:
            with Image.open(path) as image:
                edit_images.append(fit_direction_canvas(image, [], args.height, args.width)[0])

        seed = args.seed + index
        generate_kwargs = {
            "prompt": entry.get("prompt", "") or "",
            "edit_image": edit_images,
            "height": args.height,
            "width": args.width,
            "seed": seed,
            "num_inference_steps": args.steps,
            "use_kv_cache": not args.no_kv_cache,
            "use_flex_attention": not args.no_flex_attention,
            "show_progress": False,
        }
        correct = pipe(direction=direction, **generate_kwargs)
        counter = pipe(direction=counter_direction, **generate_kwargs)

        correct_path = os.path.join(args.output_dir, f"sample_{index:04d}_correct.png")
        counter_path = os.path.join(args.output_dir, f"sample_{index:04d}_counter.png")
        correct.save(correct_path)
        counter.save(counter_path)

        gt_vis = draw_labelled_directions(gt_image, direction)
        correct_vis = draw_labelled_directions(correct, direction)
        counter_vis = draw_labelled_directions(counter, counter_direction)
        gt_vis_path = os.path.join(args.output_dir, f"gt_{index:04d}_vis.png")
        correct_vis_path = os.path.join(args.output_dir, f"sample_{index:04d}_correct_vis.png")
        counter_vis_path = os.path.join(args.output_dir, f"sample_{index:04d}_counter_vis.png")
        gt_vis.save(gt_vis_path)
        correct_vis.save(correct_vis_path)
        counter_vis.save(counter_vis_path)

        row = build_row(
            index,
            [gt_vis, correct_vis, counter_vis],
            [f"[{index}] GT", "Correct direction", "Counter direction"],
            args.cell,
        )
        row_path = os.path.join(args.output_dir, f"row_{index:04d}.png")
        row.save(row_path)
        rows.append(row)

        gt_arr = np.asarray(composite_white(gt_image), dtype=np.float32) / 255.0
        correct_arr = np.asarray(composite_white(correct), dtype=np.float32) / 255.0
        counter_arr = np.asarray(composite_white(counter), dtype=np.float32) / 255.0
        entry_summary = {
            "index": index,
            **{key: entry[key] for key in ("task", "source_metadata", "source_index")},
            "prompt": entry.get("prompt", ""),
            "num_directions": len(parse_directions(direction)),
            "seed": seed,
            "mse_to_gt_correct": float(np.mean((correct_arr - gt_arr) ** 2)),
            "mse_to_gt_counter": float(np.mean((counter_arr - gt_arr) ** 2)),
            "alpha_iou_gt_correct": alpha_iou(correct, gt_image),
            "alpha_iou_gt_counter": alpha_iou(counter, gt_image),
            "alpha_iou_correct_counter": alpha_iou(correct, counter),
            "axis_align_correct": alpha_axis_alignment(correct, direction),
            "axis_align_counter": alpha_axis_alignment(counter, counter_direction),
            "correct": correct_path,
            "counter": counter_path,
            "row": row_path,
        }
        summary.append(entry_summary)
        print(
            f"[{index}] dirs={entry_summary['num_directions']} "
            f"mse(correct)={entry_summary['mse_to_gt_correct']:.4f} "
            f"mse(counter)={entry_summary['mse_to_gt_counter']:.4f} "
            f"iou(gt,correct)={entry_summary['alpha_iou_gt_correct']:.3f} "
            f"iou(gt,counter)={entry_summary['alpha_iou_gt_counter']:.3f} "
            f"iou(correct,counter)={entry_summary['alpha_iou_correct_counter']:.3f} "
            f"-> {correct_path}",
            flush=True,
        )

    with open(os.path.join(args.output_dir, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    write_task_metrics(args.output_dir, summary, [
        "mse_to_gt_correct", "mse_to_gt_counter", "alpha_iou_gt_correct", "alpha_iou_gt_counter",
        "alpha_iou_correct_counter", "axis_align_correct", "axis_align_counter",
    ])
    if rows:
        montage = Image.new(
            "RGB",
            (rows[0].width, sum(row.height for row in rows)),
            (255, 255, 255),
        )
        offset = 0
        for row in rows:
            montage.paste(row, (0, offset))
            offset += row.height
        montage.save(os.path.join(args.output_dir, "montage_all.png"))

    def mean(key: str) -> float:
        return float(np.mean([item[key] for item in summary]))

    print(
        f"Saved {len(summary)} counterfactual cases to {args.output_dir} | "
        f"mse(correct)={mean('mse_to_gt_correct'):.4f} "
        f"mse(counter)={mean('mse_to_gt_counter'):.4f} "
        f"iou(gt,correct)={mean('alpha_iou_gt_correct'):.3f} "
        f"iou(gt,counter)={mean('alpha_iou_gt_counter'):.3f} "
        f"iou(correct,counter)={mean('alpha_iou_correct_counter'):.3f}"
    )


if __name__ == "__main__":
    main()
