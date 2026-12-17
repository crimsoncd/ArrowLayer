import math
import os
from contextlib import nullcontext
from typing import Any, Union

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor

from .dataset import fit_direction_canvas
from .direction import (
    MAX_DIRECTIONS,
    DirectionEncoder,
    augment_prompt_with_direction,
    direction_to_tensors,
    direction_entries,
)
from .dit import QwenImage21DiT, patchify, unpatchify
from .lora import fuse_lora
from .scheduler import QwenImage21FlowMatchScheduler
from .text_encoder import QwenImage21TextEncoder
from .vae import QwenImage21VAE
from .weights import load_state_dict


class QwenImage21Pipeline:
    """Standalone inference and training pipeline for Qwen-Image-2.1 (RGBA T2I & Image Editing)."""

    vae_scale_factor = 16
    size_division_factor = 32
    SYS_PROMPT = "Comprehend and analyze the provided prompt."
    PROMPT_TEMPLATE_T2I = (
        f"<|im_start|>system\n{SYS_PROMPT}<|im_end|>\n"
        "<|im_start|>user\n{}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    PROMPT_TEMPLATE_TI2I = (
        f"<|im_start|>system\n{SYS_PROMPT}<|im_end|>\n"
        "<|im_start|>user\n<image1><|vision_start|><|image_pad|><|vision_end|>{}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )

    def __init__(
        self,
        dit: QwenImage21DiT | None = None,
        vae: QwenImage21VAE | None = None,
        text_encoder: QwenImage21TextEncoder | None = None,
        processor: Any | None = None,
        scheduler: QwenImage21FlowMatchScheduler | None = None,
        device: Union[str, torch.device] = "cuda",
        torch_dtype: torch.dtype = torch.bfloat16,
        cpu_offload: bool = False,
        direction_encoder: DirectionEncoder | None = None,
    ) -> None:
        self.dit = dit
        self.vae = vae
        self.text_encoder = text_encoder
        self.processor = processor
        self.scheduler = scheduler or QwenImage21FlowMatchScheduler()
        self.device = torch.device(device)
        self.torch_dtype = torch_dtype
        self.cpu_offload = cpu_offload
        self.direction_encoder = direction_encoder
        self._drop_idx: int | None = None
        self._img_token_id: int | None = None

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str | os.PathLike,
        device: Union[str, torch.device] = "cuda",
        torch_dtype: torch.dtype = torch.bfloat16,
        vae_dtype: torch.dtype | None = None,
        cpu_offload: bool = False,
        transformer_path: str | os.PathLike | None = None,
        text_encoder_path: str | os.PathLike | None = None,
        vae_path: str | os.PathLike | None = None,
        processor_path: str | os.PathLike | None = None,
        scheduler_path: str | os.PathLike | None = None,
        direction_encoder_path: str | os.PathLike | None = None,
        load_text_encoder: bool = True,
        load_vae: bool = True,
        load_dit: bool = True,
    ) -> "QwenImage21Pipeline":
        """Load Qwen-Image-2.1 components from a local model directory."""
        root = os.fspath(model_dir)
        load_device = "cpu" if cpu_offload else device
        resolved_vae_dtype = torch_dtype if vae_dtype is None else vae_dtype

        dit = (
            QwenImage21DiT.from_pretrained(
                transformer_path or os.path.join(root, "transformer"),
                dtype=torch_dtype,
                device=load_device,
            )
            if load_dit
            else None
        )
        vae = (
            QwenImage21VAE.from_pretrained(
                vae_path or os.path.join(root, "vae"),
                dtype=resolved_vae_dtype,
                device=load_device,
            )
            if load_vae
            else None
        )
        text_encoder = (
            QwenImage21TextEncoder.from_pretrained(
                text_encoder_path or os.path.join(root, "text_encoder"),
                dtype=torch_dtype,
                device=load_device,
            )
            if load_text_encoder
            else None
        )
        proc_dir = os.fspath(processor_path or os.path.join(root, "processor"))
        processor = AutoProcessor.from_pretrained(proc_dir, local_files_only=True) if os.path.exists(proc_dir) else None

        sched_dir = os.fspath(scheduler_path or os.path.join(root, "scheduler"))
        scheduler = (
            QwenImage21FlowMatchScheduler.from_pretrained(sched_dir)
            if os.path.isdir(sched_dir)
            else QwenImage21FlowMatchScheduler()
        )

        pipeline = cls(
            dit=dit,
            vae=vae,
            text_encoder=text_encoder,
            processor=processor,
            scheduler=scheduler,
            device=device,
            torch_dtype=torch_dtype,
            cpu_offload=cpu_offload,
        )
        if direction_encoder_path is not None:
            pipeline.load_direction_encoder(direction_encoder_path)
        return pipeline

    def _move_for_compute(self, module: torch.nn.Module | None, active: bool) -> None:
        if not self.cpu_offload or module is None:
            return
        target = self.device if active else torch.device("cpu")
        module.to(target)
        if not active and self.device.type == "cuda":
            torch.cuda.empty_cache()

    @classmethod
    def align_size(cls, height: int, width: int, verbose: bool = True) -> tuple[int, int]:
        aligned_h = ((height + cls.size_division_factor - 1) // cls.size_division_factor) * cls.size_division_factor
        aligned_w = ((width + cls.size_division_factor - 1) // cls.size_division_factor) * cls.size_division_factor
        if verbose and aligned_h != height:
            print(f"height % {cls.size_division_factor} != 0. Rounding up from {height} to {aligned_h}.")
        if verbose and aligned_w != width:
            print(f"width % {cls.size_division_factor} != 0. Rounding up from {width} to {aligned_w}.")
        return aligned_h, aligned_w

    @staticmethod
    def calculate_edit_dimensions(target_area: int, ratio: float, min_pixels: int | None = None) -> tuple[int, int]:
        width = math.sqrt(target_area * ratio)
        height = width / ratio
        width = round(width / 32) * 32
        height = round(height / 32) * 32
        if min_pixels is not None and width * height < min_pixels:
            beta = math.sqrt(min_pixels / (width * height))
            width = math.ceil(width * beta / 32) * 32
            height = math.ceil(height * beta / 32) * 32
        return width, height

    def _get_processor_min_pixels(self) -> int | None:
        size = getattr(getattr(self.processor, "image_processor", None), "size", None)
        if isinstance(size, dict):
            return size.get("shortest_edge")
        return getattr(size, "shortest_edge", None)

    @staticmethod
    def composite_over_white(image: Image.Image) -> Image.Image:
        if image.mode != "RGBA":
            return image
        # The Qwen3-VL encoder expects alpha composited on white; the VAE reads all 4 channels.
        canvas = Image.new("RGB", image.size, (255, 255, 255))
        canvas.paste(image, mask=image.getchannel("A"))
        return canvas

    def preprocess_image(
        self,
        image: Image.Image,
        dtype: torch.dtype | None = None,
        device: Union[str, torch.device, None] = None,
    ) -> torch.Tensor:
        arr = np.array(image, dtype=np.float32)
        tensor = torch.from_numpy(arr).to(
            device=device or self.device,
            dtype=dtype or self.torch_dtype,
        )
        tensor = tensor * (2.0 / 255.0) - 1.0
        return tensor.permute(2, 0, 1).unsqueeze(0)

    @staticmethod
    def postprocess_image(tensor: torch.Tensor) -> Image.Image:
        if tensor.ndim == 4:
            tensor = tensor[0]
        image = ((tensor + 1.0) * (255.0 / 2.0)).clamp(0.0, 255.0)
        arr = image.permute(1, 2, 0).to(device="cpu", dtype=torch.uint8).numpy()
        return Image.fromarray(arr, mode="RGBA" if arr.shape[2] == 4 else None)

    def prepare_edit_images(
        self,
        edit_image: Union[Image.Image, list[Image.Image], None],
        height: int,
        width: int,
    ) -> list[Image.Image] | None:
        if edit_image is None:
            return None
        images = edit_image if isinstance(edit_image, list) else [edit_image]
        if not images:
            return None
        min_pixels = self._get_processor_min_pixels()
        target_area = height * width
        prepared = []
        for image in images:
            rgba = image.convert("RGBA")
            new_size = self.calculate_edit_dimensions(target_area, rgba.size[0] / rgba.size[1], min_pixels)
            prepared.append(rgba.resize(new_size, resample=Image.Resampling.LANCZOS))
        return prepared

    def _module_grad_context(self, module: torch.nn.Module):
        has_grad = any(param.requires_grad for param in module.parameters())
        return nullcontext() if has_grad else torch.no_grad()

    def encode_image(
        self,
        image: Image.Image,
        tiled: bool = False,
        tile_size: int = 256,
        tile_stride: int = 192,
    ) -> torch.Tensor:
        if self.vae is None:
            raise RuntimeError("VAE is not loaded.")
        self._move_for_compute(self.vae, True)
        try:
            vae_param = next(self.vae.parameters())
            pixel_tensor = self.preprocess_image(
                image.convert("RGBA"),
                dtype=vae_param.dtype,
                device=vae_param.device,
            )
            with self._module_grad_context(self.vae):
                latents = self.vae.encode(pixel_tensor, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
            return latents.to(device=self.device, dtype=self.torch_dtype)
        finally:
            self._move_for_compute(self.vae, False)

    def encode_edit_images(
        self,
        edit_image: Union[Image.Image, list[Image.Image], None],
        height: int,
        width: int,
        tiled: bool = False,
        tile_size: int = 256,
        tile_stride: int = 192,
    ) -> tuple[list[Image.Image] | None, list[torch.Tensor] | None]:
        prepared = self.prepare_edit_images(edit_image, height, width)
        if prepared is None:
            return None, None
        if self.vae is None:
            raise RuntimeError("VAE is not loaded.")
        self._move_for_compute(self.vae, True)
        try:
            vae_param = next(self.vae.parameters())
            latents = []
            with self._module_grad_context(self.vae):
                for image in prepared:
                    pixel_tensor = self.preprocess_image(image, dtype=vae_param.dtype, device=vae_param.device)
                    encoded = self.vae.encode(pixel_tensor, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
                    latents.append(encoded.to(device=self.device, dtype=self.torch_dtype))
            return prepared, latents
        finally:
            self._move_for_compute(self.vae, False)

    @staticmethod
    def _extract_masked_hidden(hidden_states: torch.Tensor, mask: torch.Tensor):
        bool_mask = mask.bool()
        valid_lengths = bool_mask.sum(dim=1)
        selected = hidden_states[bool_mask]
        return torch.split(selected, valid_lengths.tolist(), dim=0)

    def encode_prompt(
        self,
        prompt: str = " ",
        edit_images: list[Image.Image] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        if self.text_encoder is None or self.processor is None:
            raise RuntimeError("Text encoder and processor must be loaded to encode prompts.")

        if self._drop_idx is None:
            sys_message = [{"role": "system", "content": [{"type": "text", "text": self.SYS_PROMPT}]}]
            sys_tokens = self.processor.apply_chat_template(sys_message, tokenize=True, return_dict=False)
            self._drop_idx = len(sys_tokens) if not sys_tokens or isinstance(sys_tokens[0], int) else len(sys_tokens[0])
            self._img_token_id = self.processor.tokenizer.encode("<|image_pad|>")[0]

        prompt_texts = [" " if not prompt else prompt]
        if not edit_images:
            prompts = [self.PROMPT_TEMPLATE_T2I.format(text) for text in prompt_texts]
        else:
            replacement = "<image1><|vision_start|><|image_pad|><|vision_end|>"
            for index in range(2, len(edit_images) + 1):
                replacement += f" <image{index}><|vision_start|><|image_pad|><|vision_end|>"
            template = self.PROMPT_TEMPLATE_TI2I.replace(
                "<image1><|vision_start|><|image_pad|><|vision_end|>",
                replacement,
            )
            prompts = [template.format(text) for text in prompt_texts]

        processor_kwargs: dict[str, Any] = {"text": prompts, "padding": True, "return_tensors": "pt"}
        if edit_images:
            processor_kwargs["images"] = [self.composite_over_white(img) for img in edit_images]

        self._move_for_compute(self.text_encoder, True)
        try:
            te_device = next(self.text_encoder.parameters()).device
            model_inputs = self.processor(**processor_kwargs).to(te_device)
            forward_kwargs: dict[str, Any] = {
                "input_ids": model_inputs.input_ids,
                "attention_mask": model_inputs.attention_mask,
            }
            if edit_images:
                forward_kwargs["pixel_values"] = model_inputs.pixel_values
                forward_kwargs["image_grid_thw"] = model_inputs.image_grid_thw
            if hasattr(model_inputs, "mm_token_type_ids"):
                forward_kwargs["mm_token_type_ids"] = model_inputs.mm_token_type_ids

            with self._module_grad_context(self.text_encoder):
                hidden_states = self.text_encoder(**forward_kwargs)
        finally:
            self._move_for_compute(self.text_encoder, False)

        split_hidden_states = [
            hs[self._drop_idx :] for hs in self._extract_masked_hidden(hidden_states, model_inputs.attention_mask)
        ]
        image_pad_mask = [
            sample_ids[sample_mask.bool()].eq(self._img_token_id)[self._drop_idx :]
            for sample_ids, sample_mask in zip(model_inputs.input_ids, model_inputs.attention_mask)
        ]

        attention_masks = [
            torch.ones(hs.size(0), dtype=torch.long, device=hs.device) for hs in split_hidden_states
        ]
        max_seq_len = max(hs.size(0) for hs in split_hidden_states)

        prompt_embeds = torch.stack(
            [
                torch.cat([hs, hs.new_zeros(max_seq_len - hs.size(0), hs.size(1))])
                for hs in split_hidden_states
            ]
        ).to(dtype=self.torch_dtype, device=self.device)
        prompt_embeds_mask = torch.stack(
            [torch.cat([mask, mask.new_zeros(max_seq_len - mask.size(0))]) for mask in attention_masks]
        ).to(device=self.device)
        if prompt_embeds_mask.all():
            prompt_embeds_mask = None

        edit_image_pad_mask = torch.stack(
            [torch.cat([mask, mask.new_zeros(max_seq_len - mask.size(0))]) for mask in image_pad_mask]
        ).to(device=self.device)
        return prompt_embeds, prompt_embeds_mask, edit_image_pad_mask

    def generate_noise(
        self,
        height: int,
        width: int,
        seed: int | None = None,
        rand_device: str = "cpu",
    ) -> torch.Tensor:
        latent_height = 2 * (height // (self.vae_scale_factor * 2))
        latent_width = 2 * (width // (self.vae_scale_factor * 2))
        generator = None if seed is None else torch.Generator(rand_device).manual_seed(seed)
        noise = torch.randn(
            (1, 64, latent_height, latent_width),
            generator=generator,
            device=rand_device,
            dtype=self.torch_dtype,
        )
        return noise.to(dtype=self.torch_dtype, device=self.device)

    def predict_velocity(
        self,
        latents: torch.Tensor,
        timestep: torch.Tensor,
        prompt_embeds: torch.Tensor,
        prompt_embeds_mask: torch.Tensor | None,
        edit_image_pad_mask: torch.Tensor,
        edit_latents: list[torch.Tensor] | None = None,
        kv_cache: list[dict[str, torch.Tensor]] | None = None,
        use_gradient_checkpointing: bool = False,
        use_gradient_checkpointing_offload: bool = False,
        use_flex_attention: bool = True,
        direction_tokens: torch.Tensor | None = None,
        direction_tokens_mask: torch.Tensor | None = None,
        direction_spatial: torch.Tensor | None = None,
        direction_gates: torch.Tensor | None = None,
        controller_fn: Any | None = None,
        controller_block: int | None = None,
    ) -> torch.Tensor:
        if self.dit is None:
            raise RuntimeError("DiT is not loaded.")
        latent_height, latent_width = latents.shape[2], latents.shape[3]
        direction_hidden_states = None
        if direction_tokens is not None:
            batch_size, text_len, _ = prompt_embeds.shape
            direction_len = direction_tokens.shape[1]
            direction_hidden_states = direction_tokens
            if prompt_embeds_mask is None:
                prompt_embeds_mask = torch.ones(
                    (batch_size, text_len), dtype=torch.long, device=prompt_embeds.device
                )
            else:
                prompt_embeds_mask = prompt_embeds_mask.to(device=prompt_embeds.device, dtype=torch.long)
            if direction_tokens_mask is None:
                direction_tokens_mask = torch.ones(
                    (batch_size, direction_len), dtype=torch.bool, device=prompt_embeds.device
                )
            else:
                direction_tokens_mask = direction_tokens_mask.to(device=prompt_embeds.device, dtype=torch.bool)
            prompt_embeds_mask = torch.cat([prompt_embeds_mask, direction_tokens_mask.long()], dim=1)
            edit_image_pad_mask = torch.cat(
                [
                    edit_image_pad_mask,
                    torch.zeros(
                        (batch_size, direction_len),
                        dtype=edit_image_pad_mask.dtype,
                        device=edit_image_pad_mask.device,
                    ),
                ],
                dim=1,
            )
        img_shapes = [
            [*[(1, el.shape[2], el.shape[3]) for el in (edit_latents or [])], (1, latent_height, latent_width)]
        ]
        latents = patchify(latents)
        target_seq_len = latents.shape[1]
        target_image_pad_mask = torch.ones((1, target_seq_len // 4), dtype=torch.bool, device=latents.device)
        image_pad_mask = torch.cat([edit_image_pad_mask, target_image_pad_mask], dim=1)

        edit_tokens = torch.cat([patchify(el) for el in edit_latents], dim=1) if edit_latents else None
        hidden_states = latents if edit_tokens is None else torch.cat([edit_tokens, latents], dim=1)

        model_output = self.dit(
            hidden_states=hidden_states,
            timestep=timestep / 1000,
            encoder_hidden_states=prompt_embeds,
            encoder_hidden_states_mask=prompt_embeds_mask,
            img_shapes=img_shapes,
            img_mask=image_pad_mask,
            kv_cache=kv_cache,
            use_gradient_checkpointing=use_gradient_checkpointing,
            use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
            use_flex_attention=use_flex_attention,
            token_condition=direction_spatial,
            spatial_gates=direction_gates,
            direction_hidden_states=direction_hidden_states,
            controller_fn=controller_fn,
            controller_block=controller_block,
        )
        return unpatchify(model_output[:, -target_seq_len:], latent_height, latent_width)

    def decode_latents(
        self,
        latents: torch.Tensor,
        tiled: bool = False,
        tile_size: int = 256,
        tile_stride: int = 192,
    ) -> Image.Image:
        if self.vae is None:
            raise RuntimeError("VAE is not loaded.")
        self._move_for_compute(self.vae, True)
        try:
            vae_param = next(self.vae.parameters())
            z = latents.to(device=vae_param.device, dtype=vae_param.dtype)
            image_tensor = self.vae.decode(z, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
            return self.postprocess_image(image_tensor)
        finally:
            self._move_for_compute(self.vae, False)

    def load_lora(
        self,
        lora_path_or_state_dict: str | os.PathLike | dict[str, torch.Tensor],
        alpha: float = 1.0,
        verbose: bool = True,
    ) -> int:
        if self.dit is None:
            raise RuntimeError("DiT is not loaded.")
        return fuse_lora(self.dit, lora_path_or_state_dict, alpha=alpha, verbose=verbose)

    def load_direction_encoder(
        self,
        path_or_state_dict: str | os.PathLike | dict[str, torch.Tensor],
        max_directions: int = MAX_DIRECTIONS,
        dtype: torch.dtype = torch.float32,
        verbose: bool = True,
    ) -> DirectionEncoder:
        inner_dim = getattr(self.dit, "inner_dim", None) or 4096
        state_dict = (
            path_or_state_dict
            if isinstance(path_or_state_dict, dict)
            else load_state_dict(path_or_state_dict, device="cpu")
        )
        if "name_projection.1.weight" not in state_dict:
            raise ValueError("Legacy geometry-only encoder. Use a semantic DirectionEncoder checkpoint.")
        encoder = DirectionEncoder(
            inner_dim=inner_dim,
            max_directions=max_directions,
            name_dim=state_dict["name_projection.1.weight"].shape[1],
        )
        encoder.load_state_dict(state_dict, strict=True)
        encoder.to(device=self.device, dtype=dtype)
        encoder.eval()
        encoder.requires_grad_(False)
        self.direction_encoder = encoder
        if verbose:
            print(f"Loaded direction encoder ({len(state_dict)} tensors) from {path_or_state_dict}.")
        return encoder

    @torch.no_grad()
    def encode_direction_names(
        self,
        direction: Any,
        max_directions: int = MAX_DIRECTIONS,
        name_cache: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Mean-pool frozen Qwen3-VL states for each name alone, excluding padding."""
        if self.text_encoder is None or self.processor is None:
            raise RuntimeError("Direction names require the frozen text encoder and tokenizer.")
        names = [name for name, _, _ in direction_entries(direction, max_directions)]
        dim = self.text_encoder.config.text_config.hidden_size
        result = torch.zeros(1, max_directions, dim, dtype=torch.float32)
        cache = {} if name_cache is None else name_cache
        missing = list(dict.fromkeys(name for name in names if name not in cache))
        if missing:
            batch = self.processor.tokenizer(
                missing, padding=True, add_special_tokens=False, return_tensors="pt"
            )
            if not batch["attention_mask"].any(dim=1).all():
                raise ValueError("Direction names must contain text.")
            self._move_for_compute(self.text_encoder, True)
            try:
                device = next(self.text_encoder.parameters()).device
                mask = batch["attention_mask"].to(device)
                hidden = self.text_encoder(input_ids=batch["input_ids"].to(device), attention_mask=mask)
                pooled = (hidden.float() * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
                cache.update(zip(missing, pooled.cpu().unbind(0)))
            finally:
                self._move_for_compute(self.text_encoder, False)
        for index, name in enumerate(names):
            result[0, index] = cache[name]
        return result.to(device=self.device)

    def encode_direction_condition(
        self,
        direction: Any | None,
        latent_height: int,
        latent_width: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
        if direction is None or self.direction_encoder is None:
            return None
        encoder = self.direction_encoder
        coords, mask = direction_to_tensors(
            direction,
            max_directions=encoder.max_directions,
            device=self.device,
        )
        names = self.encode_direction_names(direction, encoder.max_directions)
        tokens, spatial, gates = encoder(coords, mask, latent_height, latent_width, names)
        tokens = tokens.to(device=self.device, dtype=self.torch_dtype)
        spatial = spatial.to(device=self.device, dtype=self.torch_dtype)
        return tokens, mask.to(device=self.device), spatial, gates

    @torch.no_grad()
    def __call__(
        self,
        prompt: str = " ",
        negative_prompt: str = " ",
        cfg_scale: float = 1.0,
        edit_image: Union[Image.Image, list[Image.Image], None] = None,
        height: int = 1024,
        width: int = 1024,
        seed: int | None = None,
        rand_device: str = "cpu",
        num_inference_steps: int = 40,
        use_kv_cache: bool = True,
        use_flex_attention: bool = True,
        tiled: bool = False,
        tile_size: int = 256,
        tile_stride: int = 192,
        direction: Any | None = None,
        controller_fn: Any | None = None,
        controller_block: int | None = None,
        show_progress: bool = True,
    ) -> Image.Image:
        height, width = self.align_size(height, width)
        if direction is not None and edit_image:
            # Raw edit coordinates refer to the first full reference canvas.
            refs = edit_image if isinstance(edit_image, list) else [edit_image]
            first, direction = fit_direction_canvas(refs[0], direction, height, width)
            edit_image = [first] + [fit_direction_canvas(img, [], height, width)[0] for img in refs[1:]]
        prepared_edits, edit_latents = self.encode_edit_images(
            edit_image,
            height=height,
            width=width,
            tiled=tiled,
            tile_size=tile_size,
            tile_stride=tile_stride,
        )

        prompt_text = augment_prompt_with_direction(prompt, direction) if direction is not None else prompt
        prompt_embeds, prompt_embeds_mask, edit_image_pad_mask = self.encode_prompt(prompt_text, prepared_edits)
        if cfg_scale != 1.0:
            neg_embeds, neg_mask, neg_pad_mask = self.encode_prompt(negative_prompt, prepared_edits)

        latents = self.generate_noise(height, width, seed=seed, rand_device=rand_device)
        direction_cond = (
            self.encode_direction_condition(direction, latents.shape[2], latents.shape[3])
            if direction is not None
            else None
        )
        direction_tokens, direction_tokens_mask, direction_spatial, direction_gates = (
            direction_cond if direction_cond is not None else (None, None, None, None)
        )

        num_blocks = len(getattr(self.dit, "module", self.dit).transformer_blocks)
        kv_cache_posi = [{} for _ in range(num_blocks)] if use_kv_cache else None
        kv_cache_nega = [{} for _ in range(num_blocks)] if (use_kv_cache and cfg_scale != 1.0) else None

        self.scheduler.set_timesteps(
            num_inference_steps=num_inference_steps,
            dynamic_shift_len=latents.shape[2] * latents.shape[3],
            training=False,
        )

        self._move_for_compute(self.dit, True)
        try:
            iterator = tqdm(self.scheduler.timesteps) if show_progress else self.scheduler.timesteps
            for timestep in iterator:
                t = timestep.reshape(1).to(device=self.device, dtype=torch.float32)
                noise_pred = self.predict_velocity(
                    latents=latents,
                    timestep=t,
                    prompt_embeds=prompt_embeds,
                    prompt_embeds_mask=prompt_embeds_mask,
                    edit_image_pad_mask=edit_image_pad_mask,
                    edit_latents=edit_latents,
                    kv_cache=kv_cache_posi,
                    use_flex_attention=use_flex_attention,
                    direction_tokens=direction_tokens,
                    direction_tokens_mask=direction_tokens_mask,
                    direction_spatial=direction_spatial,
                    direction_gates=direction_gates,
                    controller_fn=controller_fn,
                    controller_block=controller_block,
                )
                if cfg_scale != 1.0:
                    noise_pred_nega = self.predict_velocity(
                        latents=latents,
                        timestep=t,
                        prompt_embeds=neg_embeds,
                        prompt_embeds_mask=neg_mask,
                        edit_image_pad_mask=neg_pad_mask,
                        edit_latents=edit_latents,
                        kv_cache=kv_cache_nega,
                        use_flex_attention=use_flex_attention,
                        controller_fn=controller_fn,
                        controller_block=controller_block,
                    )
                    noise_pred = noise_pred_nega + cfg_scale * (noise_pred - noise_pred_nega)
                latents = self.scheduler.step(noise_pred, t, latents)
        finally:
            self._move_for_compute(self.dit, False)

        return self.decode_latents(latents, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)

    def compute_training_loss(
        self,
        target_image: Image.Image,
        prompt: str,
        edit_image: Union[Image.Image, list[Image.Image], None] = None,
        direction: Any | None = None,
        use_gradient_checkpointing: bool = True,
        use_gradient_checkpointing_offload: bool = False,
        use_flex_attention: bool = True,
        min_timestep_boundary: float = 0.0,
        max_timestep_boundary: float = 1.0,
        noise_scale: float = 1.0,
        controller_fn: Any | None = None,
        controller_block: int | None = None,
    ) -> torch.Tensor:
        """Compute one Flow-Matching SFT training loss step for T2I or Image-Edit."""
        if not self.scheduler.training or self.scheduler.timesteps is None:
            self.scheduler.set_timesteps(1000, training=True)

        height, width = self.align_size(target_image.size[1], target_image.size[0], verbose=False)
        if direction is not None:
            target_image, direction = fit_direction_canvas(target_image, direction, height, width)
            if edit_image:
                refs = edit_image if isinstance(edit_image, list) else [edit_image]
                edit_image = [fit_direction_canvas(img, [], height, width)[0] for img in refs]
        elif (target_image.size[1], target_image.size[0]) != (height, width):
            target_image = target_image.resize((width, height), resample=Image.Resampling.BILINEAR)

        prepared_edits, edit_latents = self.encode_edit_images(edit_image, height=height, width=width)
        prompt_text = augment_prompt_with_direction(prompt, direction) if direction is not None else prompt
        prompt_embeds, prompt_embeds_mask, edit_image_pad_mask = self.encode_prompt(prompt_text, prepared_edits)
        input_latents = self.encode_image(target_image)
        direction_cond = (
            self.encode_direction_condition(direction, input_latents.shape[2], input_latents.shape[3])
            if direction is not None
            else None
        )
        direction_tokens, direction_tokens_mask, direction_spatial, direction_gates = (
            direction_cond if direction_cond is not None else (None, None, None, None)
        )
        return self.compute_training_loss_from_conditioning(
            input_latents=input_latents,
            prompt_embeds=prompt_embeds,
            prompt_embeds_mask=prompt_embeds_mask,
            edit_image_pad_mask=edit_image_pad_mask,
            edit_latents=edit_latents,
            direction_tokens=direction_tokens,
            direction_tokens_mask=direction_tokens_mask,
            direction_spatial=direction_spatial,
            direction_gates=direction_gates,
            use_gradient_checkpointing=use_gradient_checkpointing,
            use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
            use_flex_attention=use_flex_attention,
            min_timestep_boundary=min_timestep_boundary,
            max_timestep_boundary=max_timestep_boundary,
            noise_scale=noise_scale,
            controller_fn=controller_fn,
            controller_block=controller_block,
        )

    def compute_training_loss_from_conditioning(
        self,
        input_latents: torch.Tensor,
        prompt_embeds: torch.Tensor,
        prompt_embeds_mask: torch.Tensor | None,
        edit_image_pad_mask: torch.Tensor,
        edit_latents: list[torch.Tensor] | None = None,
        direction_tokens: torch.Tensor | None = None,
        direction_tokens_mask: torch.Tensor | None = None,
        direction_spatial: torch.Tensor | None = None,
        direction_gates: torch.Tensor | None = None,
        use_gradient_checkpointing: bool = True,
        use_gradient_checkpointing_offload: bool = False,
        use_flex_attention: bool = True,
        min_timestep_boundary: float = 0.0,
        max_timestep_boundary: float = 1.0,
        noise_scale: float = 1.0,
        controller_fn: Any | None = None,
        controller_block: int | None = None,
    ) -> torch.Tensor:
        """Flow-matching loss from precomputed latents and text conditioning."""
        if not self.scheduler.training or self.scheduler.timesteps is None:
            self.scheduler.set_timesteps(1000, training=True)

        num_steps = len(self.scheduler.timesteps)
        min_idx = int(min_timestep_boundary * num_steps)
        max_idx = int(max_timestep_boundary * num_steps)
        timestep_id = torch.randint(min_idx, max_idx, (1,))
        timestep = self.scheduler.timesteps[timestep_id].to(device=self.device, dtype=torch.float32)

        noise = torch.randn_like(input_latents) * noise_scale
        noisy_latents = self.scheduler.add_noise(input_latents, noise, timestep)
        training_target = self.scheduler.training_target(input_latents, noise, timestep)

        self._move_for_compute(self.dit, True)
        noise_pred = self.predict_velocity(
            latents=noisy_latents,
            timestep=timestep,
            prompt_embeds=prompt_embeds,
            prompt_embeds_mask=prompt_embeds_mask,
            edit_image_pad_mask=edit_image_pad_mask,
            edit_latents=edit_latents,
            kv_cache=None,
            use_gradient_checkpointing=use_gradient_checkpointing,
            use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
            use_flex_attention=use_flex_attention,
            direction_tokens=direction_tokens,
            direction_tokens_mask=direction_tokens_mask,
            direction_spatial=direction_spatial,
            direction_gates=direction_gates,
            controller_fn=controller_fn,
            controller_block=controller_block,
        )
        loss = F.mse_loss(noise_pred.float(), training_target.float())
        return loss * self.scheduler.training_weight(timestep).to(device=loss.device, dtype=loss.dtype)

