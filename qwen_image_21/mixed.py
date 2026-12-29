"""Shared metadata, cache loading and global task sampling for direction training."""

import json
import random
import re
from itertools import combinations
from pathlib import Path

import torch
from torch.utils.data import Sampler

from .direction import DIRECTION_CACHE_VERSION

CONDITIONS = ("reference", "prompt", "direction")


def conditions_for_task(task):
    return CONDITIONS if task == "edit" else ("prompt", "direction")


def dropout_combinations(conditions):
    """Nonempty subsets in canonical order, used as keys in the prompt cache."""
    for size in range(1, len(conditions) + 1):
        yield from combinations(conditions, size)


def validate_dropout_cache(items, sampler, probabilities):
    """Check active tasks before loading the DiT, even for very rare combinations."""
    for task, indices in sampler.groups.items():
        if (task == "generation" and sampler.generation_count == 0) or (
            task == "edit" and sampler.generation_count == len(sampler)
        ):
            continue
        enabled = [name for name in conditions_for_task(task) if probabilities[name] > 0]
        required = set(dropout_combinations(enabled))
        if not required:
            continue
        for index in indices:
            row = items[index]
            if not required.issubset(row.get("dropout_prompts", {})):
                raise ValueError(
                    f"Missing dropout prompts for {task} row {row['index']}. "
                    "Rebuild in a fresh directory with prepare_direction_cache.py --cache-dropout "
                    "or set all drop probabilities to 0."
                )


def apply_condition_dropout(row, probabilities):
    """Draw once per sample visit, before Accelerate transfers the batch to the device."""
    dropped = tuple(
        name for name in conditions_for_task(row["task"])
        if probabilities[name] > 0 and random.random() < probabilities[name]
    )
    sample = row.copy()
    variants = sample.pop("dropout_prompts", None)
    if dropped:
        sample.update(variants[dropped])
    if "reference" in dropped:
        sample["edit_latents"] = []
    if "direction" in dropped:
        # Keep the encoder in the DDP graph with zero semantic and spatial signal.
        for key in ("direction_mask", "direction_coords", "direction_names"):
            sample[key] = torch.zeros_like(row[key])
        sample["has_direction"] = False
    sample["dropped"] = dropped
    return sample


def read_metadata(paths: list[str]) -> list[dict]:
    """Flatten JSON arrays in argument order, preserving per-file indices."""
    rows = []
    seen = set()
    for filename in paths:
        path = Path(filename).expanduser().resolve()
        if path in seen:
            raise ValueError(f"Duplicate metadata file: {path}")
        seen.add(path)
        with path.open(encoding="utf-8-sig") as handle:
            entries = json.load(handle)
        if not isinstance(entries, list):
            raise ValueError(f"{path}: expected a JSON array")
        for index, entry in enumerate(entries):
            label = f"{path}[{index}]"
            if not isinstance(entry, dict):
                raise ValueError(f"{label}: expected a JSON object")

            def resolve_image(value):
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"{label}: expected a non-empty image path, got {value!r}")
                return str(path.parent / Path(value).expanduser())

            refs = entry.get("edit_image")
            if refs is None or refs == "":
                refs = []
            elif isinstance(refs, str):
                refs = [refs]
            if not isinstance(refs, list):
                raise ValueError(f"{label}: edit_image must be a path or list of paths")
            rows.append({
                **entry,
                "image": resolve_image(entry.get("image")),
                "edit_image": [resolve_image(ref) for ref in refs],
                "task": "edit" if refs else "generation",
                "source_metadata": str(path),
                "source_index": index,
            })
    if not rows:
        raise ValueError("Metadata contains no samples")
    return rows


def limit_by_task(indices, metadata, limit):
    if limit is None:
        return indices
    if limit < 1:
        raise ValueError("--limit-per-task must be positive")
    counts = {"generation": 0, "edit": 0}
    selected = []
    for i in indices:
        task = metadata[i]["task"]
        if counts[task] < limit:
            selected.append(i)
            counts[task] += 1
    return selected


def _cache_parts(root: Path) -> list[Path]:
    if any(root.glob("*.incomplete")):
        raise ValueError(f"Cache preparation is incomplete in {root}")
    paths = sorted(root.glob("*.pt"))
    if not paths:
        raise FileNotFoundError(f"No cache shards found under {root}")
    # Older caches also use arbitrary file names. A new multi-part cache
    # should contain every shard and no leftovers from another partition.
    parts = [re.fullmatch(r"shard-(\d+)-of-(\d+)-part-\d+\.pt", path.name) for path in paths]
    if any(parts):
        found = {(int(m[1]), int(m[2])) for m in parts if m}
        count = next(iter(found))[1]
        if not all(parts) or found != {(i, count) for i in range(count)}:
            raise ValueError(f"Missing or inconsistent cache shards in {root}")
    return paths


def load_cached_items(directories: list[str], max_directions: int) -> list[dict]:
    """Map tensor storage from disk, including pre-mixing DS-Codex cache files."""
    items = []
    seen_dirs = set()
    seen_sources = set()
    name_dim = None
    for directory in directories:
        root = Path(directory).expanduser().resolve()
        if root in seen_dirs:
            raise ValueError(f"Duplicate cache directory: {root}")
        seen_dirs.add(root)
        rows = []
        for path in _cache_parts(root):
            # torch.save uses uncompressed zip storage. mmap avoids loading a
            # separate full copy of every latent into RAM for every DDP rank.
            shard = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            for row in shard:
                if row.get("direction_cache_version") != DIRECTION_CACHE_VERSION:
                    raise ValueError(f"{path}: rebuild old cache using scripts/prepare_direction_cache.py")
                if name_dim is None:
                    name_dim = row["direction_names"].shape[-1]
                if row["direction_names"].shape != (max_directions, name_dim):
                    raise ValueError(f"{path}: inconsistent name dimensions or --max-directions")
                task = "edit" if row["edit_latents"] else "generation"
                if row.get("task", task) != task:
                    raise ValueError(f"{path}: task disagrees with reference latents at index {row['index']}")
                row["task"] = task
                if "source_metadata" in row:
                    key = (row["source_metadata"], row["source_index"])
                    if key in seen_sources:
                        raise ValueError(f"Duplicate cached metadata row {key}")
                    seen_sources.add(key)
                rows.append(row)
        if not rows:
            raise ValueError(f"Empty cache in {root}")
        items.extend(sorted(rows, key=lambda row: row["index"]))
    return items


class TaskSampler(Sampler[int]):
    """One deterministic global ordering. Accelerate partitions it across ranks."""

    def __init__(self, items, generation_ratio=None, samples_per_epoch=None, *,
                 repeat=1, world_size=1, seed=45):
        if generation_ratio is not None and not 0 <= generation_ratio <= 1:
            raise ValueError("--generation-ratio must be between 0 and 1")
        if repeat < 1 or (samples_per_epoch is not None and samples_per_epoch < 1):
            raise ValueError("Epoch length and dataset repeat must be positive")
        if samples_per_epoch is not None and repeat != 1:
            raise ValueError("Use either --samples-per-epoch or --dataset-repeat")
        self.seed = seed
        self.epoch = 0
        self.groups = {"generation": [], "edit": []}
        for i, item in enumerate(items):
            self.groups[item["task"]].append(i)
        gen, edit = self.groups["generation"], self.groups["edit"]
        if not items:
            raise ValueError("Cannot sample an empty dataset")
        if generation_ratio is not None:
            if (generation_ratio > 0 and not gen) or (generation_ratio < 1 and not edit):
                raise ValueError(f"Cannot sample generation ratio {generation_ratio} with "
                                 f"{len(gen)} generation and {len(edit)} edit samples")
        active = len(items)
        if generation_ratio in (0, 1):
            active = len(gen) if generation_ratio == 1 else len(edit)
        requested = samples_per_epoch or active * repeat
        self.size = ((requested + world_size - 1) // world_size) * world_size
        self.generation_count = None
        if generation_ratio is not None:
            self.generation_count = int(self.size * generation_ratio + 0.5)
            if 0 < generation_ratio < 1 and self.generation_count in (0, self.size):
                raise ValueError("Increase --samples-per-epoch to represent both tasks at this ratio")

    def __len__(self):
        return self.size

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)

        def draw(pool, n):
            # Exhaust shuffled passes through the pool before repeating examples.
            result = []
            while len(result) < n:
                result.extend(rng.sample(pool, min(len(pool), n - len(result))))
            return result

        gen, edit = self.groups["generation"], self.groups["edit"]
        if self.generation_count is None:
            indices = draw(gen + edit, self.size)
        else:
            indices = draw(gen, self.generation_count) + draw(edit, self.size - self.generation_count)
            rng.shuffle(indices)
        return iter(indices)
