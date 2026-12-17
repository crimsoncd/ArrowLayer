import csv
import json
import os
from typing import Any

from PIL import Image
from torch.utils.data import Dataset


def crop_and_resize(
    image: Image.Image,
    height: int | None = None,
    width: int | None = None,
    max_pixels: int | None = 1048576,
    division_factor: int = 32,
) -> Image.Image:
    """Resize and center-crop `image` to a `division_factor`-aligned resolution."""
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
        return crop_and_resize(
            rgba,
            height=self.height,
            width=self.width,
            max_pixels=self.max_pixels,
            division_factor=32,
        )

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

        return {
            "image": target_image,
            "prompt": prompt,
            "edit_image": edit_images,
            "direction": item.get("direction") or [],
        }

