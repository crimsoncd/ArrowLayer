#!/usr/bin/env python3
"""Standalone LoRA and full fine-tuning script for Qwen-Image-2.1 via Accelerate."""

import argparse
import json
import os

import accelerate
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from qwen_image_21 import (
    QwenImage21Dataset,
    QwenImage21Pipeline,
    extract_trainable_state_dict,
    fuse_lora,
    inject_lora,
    load_lora_for_training,
    save_safetensors,
)

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

DTYPE_MAP = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp32": torch.float32,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Qwen-Image-2.1 (LoRA or full DiT fine-tuning).")
    parser.add_argument(
        "--model-dir",
        default="/remote-home/Zhangkaile/models/Qwen-Image-2.1",
        help="Path to the local Qwen-Image-2.1 model directory.",
    )
    parser.add_argument("--dataset-base-path", required=True, help="Root directory for dataset paths.")
    parser.add_argument(
        "--dataset-metadata-path",
        required=True,
        help="Path to metadata (.json, .jsonl, or .csv).",
    )
    parser.add_argument("--dataset-repeat", type=int, default=1, help="Dataset repeat count per epoch.")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader worker processes.")
    parser.add_argument("--height", type=int, default=None, help="Fixed target height (omit for dynamic).")
    parser.add_argument("--width", type=int, default=None, help="Fixed target width (omit for dynamic).")
    parser.add_argument("--max-pixels", type=int, default=1048576, help="Max pixel area in dynamic mode.")

    parser.add_argument(
        "--mode",
        choices=("lora", "full"),
        default="lora",
        help="Train LoRA adapters or full DiT weights.",
    )
    parser.add_argument("--lora-rank", type=int, default=32, help="LoRA rank.")
    parser.add_argument("--lora-alpha", type=float, default=None, help="LoRA alpha (defaults to --lora-rank).")
    parser.add_argument(
        "--lora-target-modules",
        default="",
        help="Comma-separated target modules (empty = auto-detect DiT block Linear layers).",
    )
    parser.add_argument("--lora-checkpoint", default=None, help="Existing LoRA checkpoint to resume from.")
    parser.add_argument(
        "--preset-lora",
        default=None,
        help="Optional LoRA checkpoint fused into base DiT before training.",
    )
    parser.add_argument("--preset-lora-alpha", type=float, default=1.0, help="Alpha for --preset-lora.")

    parser.add_argument("--learning-rate", type=float, default=1e-4, help="AdamW learning rate.")
    parser.add_argument("--weight-decay", type=float, default=1e-2, help="AdamW weight decay.")
    parser.add_argument("--num-epochs", type=int, default=5, help="Number of training epochs.")
    parser.add_argument("--max-steps", type=int, default=None, help="Optional hard cap on training steps.")
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1, help="Gradient accumulation steps.")
    parser.add_argument(
        "--save-steps",
        type=int,
        default=None,
        help="Save checkpoint every N steps (default: save once per epoch).",
    )
    parser.add_argument("--output-dir", default="./outputs/train", help="Directory for checkpoints and args.")

    parser.add_argument(
        "--use-gradient-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable activation checkpointing on DiT blocks.",
    )
    parser.add_argument(
        "--use-gradient-checkpointing-offload",
        action="store_true",
        help="Offload gradient-checkpointed activations to CPU.",
    )
    parser.add_argument(
        "--offload-frozen",
        action="store_true",
        help="Keep frozen text encoder and VAE on CPU when not encoding.",
    )
    parser.add_argument(
        "--no-flex-attention",
        action="store_true",
        help="Use per-segment PyTorch SDPA instead of FlexAttention.",
    )
    parser.add_argument("--find-unused-parameters", action="store_true", help="Enable DDP find_unused_parameters.")
    parser.add_argument("--seed", type=int, default=None, help="Optional random seed.")
    parser.add_argument(
        "--dtype",
        choices=tuple(DTYPE_MAP.keys()),
        default="bf16",
        help="Model computation dtype (default: bf16).",
    )
    return parser.parse_args()


def save_checkpoint(
    accelerator: accelerate.Accelerator,
    dit_model: torch.nn.Module,
    output_dir: str,
    filename: str,
) -> None:
    accelerator.wait_for_everyone()
    unwrapped = accelerator.unwrap_model(dit_model)
    if accelerator.is_main_process:
        state_dict = extract_trainable_state_dict(unwrapped)
        out_path = os.path.join(output_dir, filename)
        save_safetensors(state_dict, out_path)
        print(f"Saved checkpoint ({len(state_dict)} tensors) -> {out_path}")


def main() -> None:
    args = parse_args()
    if args.seed is not None:
        accelerate.utils.set_seed(args.seed)

    dtype = DTYPE_MAP[args.dtype]
    accelerator = accelerate.Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        kwargs_handlers=[
            accelerate.DistributedDataParallelKwargs(find_unused_parameters=args.find_unused_parameters)
        ],
    )

    if accelerator.is_main_process:
        os.makedirs(args.output_dir, exist_ok=True)
        with open(os.path.join(args.output_dir, "training_args.json"), "w", encoding="utf-8") as handle:
            json.dump(vars(args), handle, indent=2, default=str)

    dataset = QwenImage21Dataset(
        base_path=args.dataset_base_path,
        metadata_path=args.dataset_metadata_path,
        height=args.height,
        width=args.width,
        max_pixels=args.max_pixels,
        repeat=args.dataset_repeat,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=True,
        collate_fn=lambda batch: batch[0],
        num_workers=args.num_workers,
    )

    pipe = QwenImage21Pipeline.from_pretrained(
        model_dir=args.model_dir,
        device=accelerator.device,
        torch_dtype=dtype,
        cpu_offload=False,
    )
    pipe.scheduler.set_timesteps(1000, training=True)

    # Freeze non-trained models.
    pipe.vae.eval()
    pipe.vae.requires_grad_(False)
    pipe.text_encoder.eval()
    pipe.text_encoder.requires_grad_(False)
    if args.offload_frozen:
        pipe.vae.to("cpu")
        pipe.text_encoder.to("cpu")
        pipe.cpu_offload = True

    if args.preset_lora is not None:
        fuse_lora(pipe.dit, args.preset_lora, alpha=args.preset_lora_alpha, verbose=accelerator.is_main_process)

    if args.mode == "lora":
        pipe.dit.eval()
        pipe.dit = inject_lora(
            pipe.dit,
            rank=args.lora_rank,
            alpha=args.lora_alpha,
            target_modules=args.lora_target_modules,
            upcast_dtype=torch.float32,
        )
        if args.lora_checkpoint is not None:
            load_lora_for_training(pipe.dit, args.lora_checkpoint)
        pipe.dit.train()
    else:
        pipe.dit.train()
        pipe.dit.requires_grad_(True)

    trainable_params = [param for param in pipe.dit.parameters() if param.requires_grad]
    if accelerator.is_main_process:
        num_trainable = sum(p.numel() for p in trainable_params)
        print(f"Training mode={args.mode} | trainable params={num_trainable:,}")

    optimizer = torch.optim.AdamW(trainable_params, lr=args.learning_rate, weight_decay=args.weight_decay)
    lr_scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer)

    pipe.dit, optimizer, dataloader, lr_scheduler = accelerator.prepare(
        pipe.dit, optimizer, dataloader, lr_scheduler
    )

    # Keep DiT on device even when --offload-frozen offloads VAE and text encoder.
    original_move_for_compute = pipe._move_for_compute

    def _move_frozen_only(module, active: bool) -> None:
        if module is pipe.dit:
            return
        original_move_for_compute(module, active)

    if args.offload_frozen:
        pipe._move_for_compute = _move_frozen_only

    global_step = 0
    stop_training = False

    for epoch in range(args.num_epochs):
        progress = tqdm(
            dataloader,
            disable=not accelerator.is_main_process,
            desc=f"Epoch {epoch + 1}/{args.num_epochs}",
        )
        for sample in progress:
            with accelerator.accumulate(pipe.dit):
                loss = pipe.compute_training_loss(
                    target_image=sample["image"],
                    prompt=sample["prompt"],
                    edit_image=sample["edit_image"],
                    use_gradient_checkpointing=args.use_gradient_checkpointing,
                    use_gradient_checkpointing_offload=args.use_gradient_checkpointing_offload,
                    use_flex_attention=not args.no_flex_attention,
                )
                accelerator.backward(loss)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            global_step += 1
            if accelerator.is_main_process:
                progress.set_postfix(loss=f"{loss.detach().float().item():.4f}", step=global_step)

            if args.save_steps is not None and global_step % args.save_steps == 0:
                save_checkpoint(accelerator, pipe.dit, args.output_dir, f"step-{global_step}.safetensors")

            if args.max_steps is not None and global_step >= args.max_steps:
                stop_training = True
                break

        if args.save_steps is None and not stop_training:
            save_checkpoint(accelerator, pipe.dit, args.output_dir, f"epoch-{epoch}.safetensors")

        if stop_training:
            break

    if args.save_steps is not None and global_step % args.save_steps != 0:
        save_checkpoint(accelerator, pipe.dit, args.output_dir, f"step-{global_step}.safetensors")
    elif args.save_steps is None and stop_training:
        save_checkpoint(accelerator, pipe.dit, args.output_dir, f"step-{global_step}.safetensors")


if __name__ == "__main__":
    main()

