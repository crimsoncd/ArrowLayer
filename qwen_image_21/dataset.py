import csv
import json
import os
from typing import Any

from PIL import Image
from torch.utils.data import Dataset

from .direction import parse_directions


def fit_direction_canvas(
    image: Image.Image, direction: Any, height: int, width: int,
) -> tuple[Image.Image, Any]:
    """Preserve the whole RGBA canvas, including arrows near its boundaries."""
    if image.size == (width, height):
        return image.convert("RGBA"), direction
    scale = min(width / image.width, height / image.height)
    w, h = max(1, round(image.width * scale)), max(1, round(image.height * scale))
    left, top = (width - w) // 2, (height - h) // 2
    canvas = Image.new("RGBA", (width, height))
    canvas.paste(image.convert("RGBA").resize((w, h), Image.Resampling.BILINEAR), (left, top))

    def transform(point):
        x, y = point
        return [(x * w + 1000 * left) / width, (y * h + 1000 * top) / height]

    return canvas, [
        {name: [transform(tail), transform(head)]}
        for name, tail, head in parse_directions(direction)
    ]


def _target_size(
    image: Image.Image,
    height: int | None = None,
    width: int | None = None,
    max_pixels: int | None = 1048576,
    division_factor: int = 32,
) -> tuple[int, int]:
    orig_w, orig_h = image.size
    if height is None or width is None:
        target_h, target_w = orig_h, orig_w
        if max_pixels is not None and target_w * target_h > max_pixels:
            scale = (target_w * target_h / max_pixels) ** 0.5
            target_h, target_w = int(target_h / scale), int(target_w / scale)
        target_h = max(division_factor, (target_h // division_factor) * division_factor)
        target_w = max(division_factor, (target_w // division_factor) * division_factor)
    else:
        target_h, target_w = height, width

    return target_h, target_w


def crop_and_resize(
    image: Image.Image,
    height: int | None = None,
    width: int | None = None,
    max_pixels: int | None = 1048576,
    division_factor: int = 32,
) -> Image.Image:
    """Center-crop ordinary samples without direction metadata."""
    target_h, target_w = _target_size(image, height, width, max_pixels, division_factor)
    orig_w, orig_h = image.size
    scale = max(target_w / orig_w, target_h / orig_h)
    resized_w = round(orig_w * scale)
    resized_h = round(orig_h * scale)
    if (resized_w, resized_h) != (orig_w, orig_h):
        image = image.resize((resized_w, resized_h), resample=Image.Resampling.BILINEAR)

    if (resized_w, resized_h) != (target_w, target_h):
        left = (resized_w - target_w) // 2
        top = (resized_h - target_h) // 2
        image = image.crop((left, top, left + target_w, top + target_h))
    return image


class QwenImage21Dataset(Dataset):
    """Dataset for Qwen-Image-2.1 T2I and Image-Edit RGBA training (`.json`, `.jsonl`, or `.csv`)."""

    def __init__(
        self,
        base_path: str | os.PathLike,
        metadata_path: str | os.PathLike,
        height: int | None = None,
        width: int | None = None,
        max_pixels: int | None = 1048576,
        repeat: int = 1,
        has_edit_image: bool | None = None,
    ) -> None:
        self.base_path = os.fspath(base_path)
        self.metadata_path = os.fspath(metadata_path)
        self.height = height
        self.width = width
        self.max_pixels = max_pixels
        self.repeat = repeat
        self.has_edit_image = has_edit_image
        self.items = self._load_metadata(self.metadata_path)

    @staticmethod
    def _load_metadata(metadata_path: str) -> list[dict[str, Any]]:
        if metadata_path.endswith(".json"):
            with open(metadata_path, "r", encoding="utf-8") as handle:
                return json.load(handle)
        if metadata_path.endswith(".jsonl"):
            with open(metadata_path, "r", encoding="utf-8") as handle:
                return [json.loads(line.strip()) for line in handle if line.strip()]
        if metadata_path.endswith(".csv"):
            with open(metadata_path, "r", encoding="utf-8", newline="") as handle:
                return list(csv.DictReader(handle))
        raise ValueError(f"Unsupported metadata extension: {metadata_path} (expected .json, .jsonl, or .csv)")

    def _resolve_path(self, path: str) -> str:
        return path if os.path.isabs(path) else os.path.join(self.base_path, path)

    def _load_rgba(self, path: str) -> Image.Image:
        with Image.open(self._resolve_path(path)) as img:
            rgba = img.convert("RGBA")
        return rgba

    def _parse_edit_paths(self, raw_edit: Any) -> list[str]:
        if raw_edit is None or raw_edit == "":
            return []
        if isinstance(raw_edit, list):
            return [str(p) for p in raw_edit if p]
        if isinstance(raw_edit, str):
            stripped = raw_edit.strip()
            if stripped.startswith("["):
                parsed = json.loads(stripped)
                return [str(p) for p in parsed if p]
            return [stripped]
        raise TypeError(f"Unsupported edit_image field type: {type(raw_edit).__name__}")

    def __len__(self) -> int:
        return len(self.items) * self.repeat

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = self.items[index % len(self.items)]
        target_image = self._load_rgba(item["image"])
        prompt = item.get("prompt", "") or ""

        edit_paths = self._parse_edit_paths(item.get("edit_image"))
        if self.has_edit_image is False:
            edit_images = None
        elif self.has_edit_image is True and not edit_paths:
            raise ValueError(f"Expected 'edit_image' in metadata entry at index {index % len(self.items)}.")
        else:
            edit_images = [self._load_rgba(path) for path in edit_paths] if edit_paths else None

        direction = item.get("direction") or []
        if "direction" in item:
            h, w = _target_size(target_image, self.height, self.width, self.max_pixels)
            target_image, direction = fit_direction_canvas(target_image, direction, h, w)
            if edit_images:
                edit_images = [fit_direction_canvas(img, [], h, w)[0] for img in edit_images]
        else:
            target_image = crop_and_resize(target_image, self.height, self.width, self.max_pixels)
            if edit_images:
                edit_images = [
                    crop_and_resize(img, self.height, self.width, self.max_pixels) for img in edit_images
                ]

        return {
            "image": target_image,
            "prompt": prompt,
            "edit_image": edit_images,
            "direction": direction,
        }

