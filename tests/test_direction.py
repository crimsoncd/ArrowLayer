import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from PIL import Image
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen3VLConfig, Qwen3VLForConditionalGeneration

from qwen_image_21 import (
    DirectionEncoder, QwenImage21DiT, QwenImage21Pipeline, QwenImage21TextEncoder,
    augment_prompt_with_direction, auto_detect_lora_target_modules, direction_to_tensors,
    extract_trainable_state_dict, fit_direction_canvas, fuse_lora, inject_lora,
    load_lora_for_training, save_safetensors,
)

from scripts import prepare_direction_cache


WORKER = [
    {"Head": [[760, 550], [748, 561]]},
    {"Left leg": [[728, 673], [716, 819]]},
    {"Right leg": [[760, 692], [780, 819]]},
]


def tiny_dit():
    return QwenImage21DiT(
        num_layers=4, num_attention_heads=2, attention_head_dim=32,
        axes_dims_rope=(8, 12, 12), context_in_dim=64,
    )


def tiny_pipe():
    vocab = ["[PAD]", "[UNK]", "Head", "Left", "Right", "leg"]
    tokenizer = Tokenizer(models.WordLevel({w: i for i, w in enumerate(vocab)}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    processor = SimpleNamespace(tokenizer=PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, pad_token="[PAD]", unk_token="[UNK]",
    ))
    config = Qwen3VLConfig(
        text_config=dict(
            vocab_size=64, hidden_size=64, intermediate_size=128, num_hidden_layers=1,
            num_attention_heads=2, num_key_value_heads=2, head_dim=32,
            rope_scaling={"rope_type": "default", "mrope_section": [4, 6, 6]},
        ),
        vision_config=dict(
            depth=1, hidden_size=64, intermediate_size=128, num_heads=2,
            out_hidden_size=64, deepstack_visual_indexes=[],
        ),
    )
    text = QwenImage21TextEncoder(Qwen3VLForConditionalGeneration(config)).eval()
    return QwenImage21Pipeline(
        dit=tiny_dit(), direction_encoder=DirectionEncoder(inner_dim=64, name_dim=64),
        text_encoder=text, processor=processor, device="cpu", torch_dtype=torch.float32,
    )


class DirectionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_full_canvas(self):
        for size, expected in [
            ((1024, 512), [[0, 250], [1000, 750]]),
            ((512, 1024), [[250, 0], [750, 1000]]),
            ((512, 512), [[0, 0], [1000, 1000]]),
        ]:
            img = Image.new("RGBA", size, "red")
            out, arrows = fit_direction_canvas(img, [{"Head": [[0, 0], [1000, 1000]]}], 512, 512)
            self.assertEqual(arrows[0]["Head"], expected)
            self.assertEqual(out.getbbox(), tuple(int(v * 0.512) for point in expected for v in point))
        self.assertEqual(fit_direction_canvas(img, WORKER, 512, 512)[1], WORKER)

    def test_semantics_permutations_and_mask(self):
        pipe = tiny_pipe()
        names_cache = {}
        names = pipe.encode_direction_names(WORKER, name_cache=names_cache)
        self.assertFalse(names.requires_grad)
        self.assertEqual(len(names_cache), 3)
        torch.testing.assert_close(names[:, 0], pipe.encode_direction_names(WORKER[:1])[:, 0])
        self.assertFalse(torch.equal(names[:, 1], names[:, 2]))
        self.assertEqual(augment_prompt_with_direction("worker", WORKER),
                         augment_prompt_with_direction("worker", WORKER[::-1]))
        for a, b in zip(pipe.encode_direction_condition(WORKER, 4, 6),
                        pipe.encode_direction_condition(WORKER[::-1], 4, 6)):
            torch.testing.assert_close(a, b)
        coords, mask = direction_to_tensors(WORKER)
        enc = pipe.direction_encoder
        tokens, spatial, _ = enc(coords, mask, 4, 6, names)
        perm = [2, 1, 0, 5, 3, 7, 6, 4]
        reordered, pooled, _ = enc(coords[:, perm], mask[:, perm], 4, 6, names[:, perm])
        torch.testing.assert_close(tokens[:, perm], reordered)
        torch.testing.assert_close(spatial, pooled)
        renamed, swapped, _ = enc(coords, mask, 4, 6, names[:, [0, 2, 1, 3, 4, 5, 6, 7]])
        self.assertFalse(torch.equal(tokens, renamed))
        self.assertFalse(torch.equal(spatial, swapped))
        self.assertFalse(tokens[:, 3:].any())
        empty = pipe.encode_direction_condition([], 4, 6)
        self.assertFalse(any(t.any() for t in empty[:3]))
        self.assertIsNone(pipe.encode_direction_condition(None, 4, 6))

    def test_cache_matches_standalone_edit(self):
        pipe = tiny_pipe()
        pipe.vae = torch.nn.Linear(1, 1)
        pipe.vae.encode = Mock(return_value=torch.zeros(1, 64, 4, 4))
        pipe.encode_prompt = Mock(return_value=(
            torch.zeros(1, 5, 64), None, torch.tensor([[True, True, True, True, False]]),
        ))
        pipe.decode_latents = Mock()
        image = Image.new("RGBA", (128, 64), "red")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "canvas.png"
            image.save(path)
            metadata = Path(tmp) / "metadata.json"
            metadata.write_text(json.dumps([{
                "image": str(path), "edit_image": [str(path)],
                "prompt": "worker", "direction": WORKER,
            }]))
            argv = ["prepare_direction_cache.py", "--metadata-path", str(metadata),
                    "--output-dir", tmp, "--height", "64", "--width", "64", "--device", "cpu"]
            with patch("sys.argv", argv), torch.no_grad(), patch.object(
                QwenImage21Pipeline, "from_pretrained", return_value=pipe,
            ):
                prepare_direction_cache.main()
            row = torch.load(next(Path(tmp).glob("*.pt")), weights_only=True)[0]

        prompt, refs = pipe.encode_prompt.call_args.args
        self.assertEqual(refs[0].getbbox(), (0, 16, 64, 48))
        self.assertIn("Head: tail (760.0, 525.0)", prompt)
        with patch.object(pipe, "encode_direction_condition", wraps=pipe.encode_direction_condition) as encode:
            pipe(prompt="worker", edit_image=image, direction=WORKER[::-1], height=64, width=64,
                 num_inference_steps=2, use_flex_attention=False, show_progress=False)
        self.assertEqual(prompt, pipe.encode_prompt.call_args.args[0])
        transformed = encode.call_args.args[0]
        coords, mask = direction_to_tensors(transformed)
        torch.testing.assert_close(row["direction_coords"], coords[0])
        torch.testing.assert_close(row["direction_mask"], mask[0])
        torch.testing.assert_close(row["direction_names"], pipe.encode_direction_names(transformed)[0].bfloat16())

    def test_training_and_cache(self):
        pipe = tiny_pipe()
        mods = auto_detect_lora_target_modules(pipe.dit, min_dim=32)
        pipe.dit = inject_lora(pipe.dit, rank=4, target_modules=mods)
        t, mask, s, gates = pipe.encode_direction_condition(WORKER, 4, 6)
        kw = dict(
            prompt_embeds=torch.randn(1, 5, 64), prompt_embeds_mask=None,
            edit_image_pad_mask=torch.tensor([[False, True, False, False, False]]),
            edit_latents=[torch.randn(1, 64, 2, 2)], direction_tokens=t,
            direction_tokens_mask=mask, direction_spatial=s, direction_gates=gates,
            use_flex_attention=False,
        )
        x = torch.randn(1, 64, 4, 6)
        loss = pipe.compute_training_loss_from_conditioning(x, **kw)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue((gates.grad.abs() > 0).all())
        self.assertTrue(pipe.direction_encoder.name_projection[1].weight.grad.abs().sum() > 0)
        self.assertTrue(any(p.grad is not None and p.grad.any() for p in pipe.dit.parameters()))
        self.assertTrue(all(p.grad is None for p in pipe.text_encoder.parameters()))
        with torch.no_grad():
            cache = [{} for _ in range(4)]
            for step in [871.23, 310.5]:
                ts = torch.tensor([step])
                x = torch.randn_like(x)
                torch.testing.assert_close(pipe.predict_velocity(x, ts, kv_cache=cache, **kw),
                                           pipe.predict_velocity(x, ts, **kw))
        state = pipe.direction_encoder.state_dict()
        pipe.load_direction_encoder(state, verbose=False)
        for a, b in zip((t, mask, s, gates), pipe.encode_direction_condition(WORKER, 4, 6)):
            torch.testing.assert_close(a, b)

    def test_bf16_keeps_timestep_precision(self):
        pipe = QwenImage21Pipeline(dit=tiny_dit().bfloat16(), device="cpu", torch_dtype=torch.bfloat16)
        pipe.scheduler.set_timesteps(1000, training=True)
        seen = []
        pipe.dit.time_text_embed.time_proj.register_forward_pre_hook(
            lambda _module, args: seen.append(args[0].clone())
        )
        with patch("torch.randint", return_value=torch.tensor([37])):
            pipe.compute_training_loss_from_conditioning(
                torch.randn(1, 64, 4, 4).bfloat16(), torch.randn(1, 5, 64).bfloat16(),
                None, torch.zeros(1, 5, dtype=torch.bool),
                use_flex_attention=False, use_gradient_checkpointing=False,
            )
        self.assertEqual(seen[0].dtype, torch.float32)
        torch.testing.assert_close(seen[0][0], pipe.scheduler.timesteps[37] / 1000)

    def test_lora_scale_and_precision(self):
        base = tiny_dit()
        mods = auto_detect_lora_target_modules(base, min_dim=32)
        model = inject_lora(copy.deepcopy(base), rank=4, alpha=8, target_modules=mods)
        with torch.no_grad():
            for n, p in model.named_parameters():
                if "lora_B" in n:
                    p.normal_(0, 0.05)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "lora.safetensors"
            save_safetensors(extract_trainable_state_dict(model), path)
            fused = copy.deepcopy(base)
            self.assertEqual(fuse_lora(fused, path, verbose=False), len(mods))
            for alpha in (8, 4):
                resume = inject_lora(copy.deepcopy(base), rank=4, alpha=alpha, target_modules=mods)
                load_lora_for_training(resume, path)
                for name in mods:
                    layer = model.get_submodule(name)
                    x = torch.randn(3, layer.in_features)
                    torch.testing.assert_close(layer(x), fused.get_submodule(name)(x))
                    torch.testing.assert_close(layer(x), resume.get_submodule(name)(x))
        mixed = inject_lora(base.bfloat16(), rank=4, target_modules=mods)
        for p in mixed.parameters():
            self.assertEqual(p.dtype, torch.float32 if p.requires_grad else torch.bfloat16)
