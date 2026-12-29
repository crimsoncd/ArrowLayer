import json
import tempfile
import unittest
from itertools import product
from pathlib import Path
from unittest.mock import Mock, patch

import torch
from PIL import Image

from qwen_image_21.direction import DIRECTION_CACHE_VERSION
from qwen_image_21.mixed import (
    CONDITIONS, TaskSampler, apply_condition_dropout, limit_by_task, load_cached_items, read_metadata,
    validate_dropout_cache,
)
from scripts import evaluate_direction, evaluate_direction_counter, prepare_direction_cache


class MixedTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.paths = []
        for task in ("generation", "edit"):
            folder = self.root / task
            folder.mkdir()
            path = folder / "metadata.json"
            Image.new("RGBA", (64, 32), "green").save(folder / "gt.png")
            sample = {"image": "gt.png", "prompt": "layer", "direction": [{"Head": [[0, 0], [500, 500]]}]}
            empty = dict(sample, direction=[])
            if task == "edit":
                Image.new("RGBA", (64, 32), "red").save(folder / "ref.png")
                sample["edit_image"] = ["ref.png"]
                empty["edit_image"] = "ref.png"
            path.write_text(json.dumps([sample, empty]))
            self.paths.append(str(path))

    def test_metadata(self):
        rows = read_metadata(self.paths)
        self.assertEqual([r["task"] for r in rows], ["generation"] * 2 + ["edit"] * 2)
        self.assertEqual([r["source_index"] for r in rows], [0, 1, 0, 1])
        self.assertEqual(rows[0]["edit_image"], [])
        self.assertEqual(rows[2]["edit_image"], [str(self.root / "edit/ref.png")])
        self.assertEqual(rows[2]["edit_image"], rows[3]["edit_image"])
        self.assertNotEqual(rows[0]["image"], rows[2]["image"])
        self.assertEqual(limit_by_task(range(4), rows, 1), [0, 2])
        with self.assertRaisesRegex(ValueError, "Duplicate metadata"):
            read_metadata(self.paths * 2)

    def test_global_sampling(self):
        rows = read_metadata(self.paths)
        sampler = TaskSampler(rows, 0.25, 13, world_size=4, seed=14)
        first = list(sampler)
        self.assertEqual(len(first), 16)
        self.assertEqual(first.count(0), 2)
        self.assertEqual(first.count(1), 2)
        self.assertEqual(first.count(2), 6)
        self.assertEqual(first.count(3), 6)
        self.assertEqual(first, list(sampler))
        sampler.set_epoch(1)
        self.assertNotEqual(first, list(sampler))
        self.assertEqual(set(TaskSampler(rows, 0)), {2, 3})
        self.assertEqual(set(TaskSampler(rows, 1)), {0, 1})
        self.assertEqual(sorted(TaskSampler(rows)), [0, 1, 2, 3])
        with self.assertRaises(ValueError):
            TaskSampler(rows[:2], 0.5)
        with self.assertRaises(ValueError):
            TaskSampler(rows, 1.1)

    def test_cache_new_and_existing(self):
        cache = self.root / "cache"
        pipe = Mock()
        pipe.encode_image.return_value = torch.zeros(1, 64, 2, 2)
        pipe.encode_edit_images.side_effect = lambda images, **kw: (
            images, [torch.zeros(1, 64, 2, 2)] if images else None,
        )
        pipe.encode_prompt.return_value = (torch.zeros(1, 6, 64), None, torch.zeros(1, 6, dtype=torch.bool))
        pipe.encode_direction_names.return_value = torch.zeros(1, 8, 64)
        argv = ["cache", "--metadata-path", self.paths[0], "--metadata-path", self.paths[1],
                "--output-dir", str(cache), "--save-every", "2", "--height", "32", "--width", "32"]
        with patch("sys.argv", argv), patch.object(prepare_direction_cache.QwenImage21Pipeline,
                                                   "from_pretrained", return_value=pipe):
            prepare_direction_cache.main()
        self.assertEqual(len(list(cache.glob("*.pt"))), 2)
        old = self.root / "old"
        old.mkdir()
        torch.save([dict(index=0, direction_cache_version=DIRECTION_CACHE_VERSION,
                         direction_names=torch.zeros(8, 64), edit_latents=[torch.zeros(64, 2, 2)])],
                   old / "shard-00-of-01.pt")
        items = load_cached_items([str(cache), str(old)], 8)
        self.assertEqual([row["task"] for row in items], ["generation"] * 2 + ["edit"] * 3)
        self.assertEqual([row["index"] for row in items], [0, 1, 2, 3, 0])
        self.assertFalse(items[3]["has_direction"])
        self.assertTrue(items[3]["edit_latents"])
        self.assertIsNone(pipe.encode_prompt.call_args_list[0].args[1])
        self.assertEqual(len(pipe.encode_prompt.call_args_list[2].args[1]), 1)
        with self.assertRaisesRegex(ValueError, "Duplicate cache"):
            load_cached_items([str(cache)] * 2, 8)
        (cache / "shard.incomplete").touch()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            load_cached_items([str(cache)], 8)

    def test_missing_cache_shard(self):
        (self.root / "shard-00-of-02-part-00000001.pt").touch()
        with self.assertRaisesRegex(ValueError, "Missing or inconsistent"):
            load_cached_items([str(self.root)], 8)

    def test_edit_only_cache_and_dropout(self):
        cache = self.root / "cache"
        pipe = Mock()
        pipe.encode_image.return_value = torch.ones(1, 64, 2, 2)
        pipe.encode_edit_images.side_effect = lambda images, **kw: (images, [torch.ones(1, 64, 2, 2)])
        pipe.encode_direction_names.return_value = torch.ones(1, 8, 64)

        def encode(text, refs):
            signals = [bool(refs), "layer" in text, "Direction information" in text]
            return torch.tensor([[signals]]), None, torch.tensor([[bool(refs)]])

        pipe.encode_prompt.side_effect = encode
        argv = ["cache", "--edit-only", "--cache-dropout", "--metadata-path", *self.paths,
                "--output-dir", str(cache), "--height", "32", "--width", "32"]
        with patch("sys.argv", argv), patch.object(prepare_direction_cache.QwenImage21Pipeline,
                                                   "from_pretrained", return_value=pipe):
            prepare_direction_cache.main()
        rows = load_cached_items([str(cache)], 8)
        self.assertEqual([row["index"] for row in rows], [2, 3])
        row, empty = rows
        self.assertEqual(len(row["dropout_prompts"]), 7)
        for flags in product((1, 0), repeat=3):
            with self.subTest(flags=flags):
                sample = apply_condition_dropout(row, dict(zip(CONDITIONS, flags)))
                ref, prompt, direction = [not flag for flag in flags]
                self.assertEqual(sample["prompt_embeds"].tolist(), [[ref, prompt, direction]])
                self.assertEqual(sample["edit_image_pad_mask"].tolist(), [ref])
                self.assertEqual(bool(sample["edit_latents"]), ref)
                for key in ("direction_mask", "direction_names", "direction_coords"):
                    self.assertEqual(bool(sample[key].any()), direction)
                self.assertEqual(sample["has_direction"], direction)
                self.assertEqual(sample["task"], "edit")
                self.assertIs(sample["target_latents"], row["target_latents"])
                self.assertNotIn("dropout_prompts", sample)
        # An explicit empty suffix is also removed on direction dropout.
        self.assertEqual(empty["dropout_prompts"][("direction",)]["prompt_embeds"].tolist(), [[1, 1, 0]])
        with patch("random.random", side_effect=[0.1, 0.6, 0.8, 0.5, 0.3, 0.2]):
            probs = dict.fromkeys(CONDITIONS, 0.5)
            self.assertEqual(apply_condition_dropout(row, probs)["dropped"], ("reference",))
            self.assertEqual(apply_condition_dropout(row, probs)["dropped"], ("prompt", "direction"))

    def test_dropout_cache_compatibility(self):
        rows = [dict(index=0, task="generation"), dict(index=1, task="edit")]
        probs = dict.fromkeys(CONDITIONS, 0.0)
        validate_dropout_cache(rows, TaskSampler(rows), probs)
        self.assertEqual(apply_condition_dropout(rows[1], probs)["dropped"], ())
        probs["reference"] = 1.0
        validate_dropout_cache(rows, TaskSampler(rows, 1), probs)
        self.assertEqual(apply_condition_dropout(rows[0], probs)["dropped"], ())
        with self.assertRaisesRegex(ValueError, "--cache-dropout"):
            validate_dropout_cache(rows, TaskSampler(rows, 0), probs)

    def test_evaluation_by_task(self):
        for script in (evaluate_direction, evaluate_direction_counter):
            output = self.root / script.__name__
            pipe = Mock(return_value=Image.new("RGBA", (64, 64), "green"))
            argv = ["eval", "--metadata-path", *self.paths, "--output-dir", str(output),
                    "--limit-per-task", "1", "--height", "64", "--width", "64"]
            with patch("sys.argv", argv), patch.object(script.QwenImage21Pipeline, "from_pretrained", return_value=pipe):
                script.main()
            metrics = json.loads((output / "summary_by_task.json").read_text())
            self.assertEqual({k: v["samples"] for k, v in metrics.items()}, {"generation": 1, "edit": 1})
            rows = json.loads((output / "summary.json").read_text())
            self.assertEqual([row["index"] for row in rows], [0, 2])
            self.assertEqual([row["source_index"] for row in rows], [0, 0])
            self.assertFalse(pipe.call_args_list[0].kwargs["edit_image"])
            self.assertTrue(pipe.call_args_list[-1].kwargs["edit_image"])
