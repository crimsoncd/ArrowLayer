#!/usr/bin/env python3
"""Build a labeled montage comparing GT and multiple evaluation output directories."""

import argparse
import os

from PIL import Image, ImageDraw


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--indices", required=True, help="Comma-separated metadata indices.")
    parser.add_argument("--baseline-dir", default=None)
    parser.add_argument("--lora-dir", required=True)
    parser.add_argument("--reverse-dir", default=None)
    parser.add_argument("--no-direction-dir", default=None)
    parser.add_argument("--output", required=True)
    parser.add_argument("--cell", type=int, default=384)
    return parser.parse_args()


def load_cell(path: str, cell: int) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB").resize((cell, cell), Image.Resampling.LANCZOS)


def main() -> None:
    args = parse_args()
    indices = [int(part) for part in args.indices.split(",") if part.strip()]
    columns = [("GT", None)]
    if args.baseline_dir:
        columns.append(("baseline", args.baseline_dir))
    columns.append(("lora", args.lora_dir))
    if args.reverse_dir:
        columns.append(("reversed", args.reverse_dir))
    if args.no_direction_dir:
        columns.append(("no_cond", args.no_direction_dir))

    cell = args.cell
    label_height = 24
    canvas = Image.new(
        "RGB",
        (cell * len(columns), (cell + label_height) * len(indices)),
        (255, 255, 255),
    )
    draw = ImageDraw.Draw(canvas)
    for row, index in enumerate(indices):
        for col, (label, directory) in enumerate(columns):
            if directory is None:
                path = os.path.join(args.lora_dir, f"gt_{index:04d}_vis.png")
            else:
                path = os.path.join(directory, f"sample_{index:04d}_vis.png")
                if not os.path.exists(path):
                    path = os.path.join(directory, f"gt_{index:04d}_vis.png")
            x = col * cell
            y = row * (cell + label_height)
            if os.path.exists(path):
                canvas.paste(load_cell(path, cell), (x, y + label_height))
            draw.text((x + 6, y + 4), f"[{index}] {label}", fill=(0, 0, 0))
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    canvas.save(args.output)
    print(f"Saved montage -> {args.output}")


if __name__ == "__main__":
    main()
