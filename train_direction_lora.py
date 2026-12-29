#!/usr/bin/env python3
"""Train LoRA + direction conditioning for Qwen-Image-2.1 on cached tensors."""

import argparse
import json
import os
from functools import partial

import accelerate
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from qwen_image_21.mixed import (
    CONDITIONS, TaskSampler, apply_condition_dropout, load_cached_items, validate_dropout_cache,
)
from qwen_image_21 import (
    MAX_DIRECTIONS,
    DirectionEncoder,
    QwenImage21Pipeline,
    extract_trainable_state_dict,
    fuse_lora,
    inject_lora,
    load_lora_for_training,
    load_state_dict,
    save_safetensors,
)

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

DTYPE_MAP = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp32": torch.float32,
}


def probability(value):
    value = float(value)
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError("expected a probability in [0, 1]")
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train directional LoRA for Qwen-Image-2.1.")
    parser.add_argument("--model-dir", default="/remote-home/Zhangkaile/models/Qwen-Image-2.1")
    parser.add_argument("--cache-dir", nargs="+", action="extend", required=True,
                        help="One or more directories with DS-Codex cache shards.")
    parser.add_argument("--generation-ratio", type=float,
                        help="Generation fraction per global epoch [0,1]. Default: sample by dataset size.")
    for name in CONDITIONS:
        parser.add_argument(f"--drop-{name}-prob", type=probability, default=0.0,
                            help=f"Independent per-sample {name} dropout probability (requires --cache-dropout).")
    parser.add_argument("--samples-per-epoch", type=int,
                        help="Total draws across ranks, rounded up to a multiple of the world size.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--dataset-repeat", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)

    parser.add_argument("--mode", choices=("lora", "full"), default="lora")
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--lora-alpha", type=float, default=None)
    parser.add_argument("--lora-target-modules", default="")
    parser.add_argument("--lora-checkpoint", default=None)
    parser.add_argument("--direction-checkpoint", default=None)
    parser.add_argument("--preset-lora", default=None)
    parser.add_argument("--preset-lora-alpha", type=float, default=1.0)
    parser.add_argument("--max-directions", type=int, default=MAX_DIRECTIONS)

    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--encoder-learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--encoder-weight-decay", type=float, default=0.0)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--num-epochs", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--save-steps", type=int, default=None)
    parser.add_argument("--log-steps", type=int, default=10)

    parser.add_argument(
        "--use-gradient-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--use-gradient-checkpointing-offload", action="store_true")
    parser.add_argument("--no-flex-attention", action="store_true")
    parser.add_argument("--find-unused-parameters", action="store_true")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--dtype",
        choices=tuple(DTYPE_MAP.keys()),
        default="bf16",
    )
    return parser.parse_args()


def single_sample(batch, probabilities):
    # Generation and editing have different sequence lengths and reference counts.
    return apply_condition_dropout(batch[0], probabilities)


def save_checkpoint(
    accelerator: accelerate.Accelerator,
    pipe: QwenImage21Pipeline,
    output_dir: str,
    name: str,
    mode: str,
) -> None:
    accelerator.wait_for_everyone()
    unwrapped_dit = accelerator.unwrap_model(pipe.dit)
    unwrapped_encoder = accelerator.unwrap_model(pipe.direction_encoder)
    if accelerator.is_main_process:
        state_dict = extract_trainable_state_dict(unwrapped_dit)
        lora_name = "lora" if mode == "lora" else "full"
        dit_path = os.path.join(output_dir, f"{lora_name}-{name}.safetensors")
        save_safetensors(state_dict, dit_path)
        encoder_state = {
            key: value.detach().cpu().contiguous()
            for key, value in unwrapped_encoder.state_dict().items()
        }
        encoder_path = os.path.join(output_dir, f"direction_encoder-{name}.safetensors")
        save_safetensors(encoder_state, encoder_path)
        print(
            f"Saved checkpoint {name}: {len(state_dict)} dit tensors -> {dit_path}; "
            f"{len(encoder_state)} encoder tensors -> {encoder_path}",
            flush=True,
        )


def main() -> None:
    args = parse_args()
    if args.seed is not None:
        accelerate.utils.set_seed(args.seed)
    dtype = DTYPE_MAP[args.dtype]

    accelerator = accelerate.Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        kwargs_handlers=[
            accelerate.DistributedDataParallelKwargs(
                find_unused_parameters=args.find_unused_parameters
            )
        ],
    )

    if accelerator.is_main_process:
        os.makedirs(args.output_dir, exist_ok=True)
        with open(os.path.join(args.output_dir, "training_args.json"), "w", encoding="utf-8") as handle:
            json.dump(vars(args), handle, indent=2, default=str)

    items = load_cached_items(args.cache_dir, args.max_directions)
    name_dim = items[0]["direction_names"].shape[-1]
    sampler = TaskSampler(
        items, args.generation_ratio, args.samples_per_epoch,
        repeat=args.dataset_repeat, world_size=accelerator.num_processes,
        seed=args.seed if args.seed is not None else 45,
    )
    drop_probs = {name: getattr(args, f"drop_{name}_prob") for name in CONDITIONS}
    validate_dropout_cache(items, sampler, drop_probs)
    if accelerator.is_main_process:
        print(
            f"Loaded {len(items)} samples: generation={len(sampler.groups['generation'])} "
            f"edit={len(sampler.groups['edit'])} with_direction={sum(item['has_direction'] for item in items)}. "
            f"Global samples per epoch={len(sampler)} generation_ratio={args.generation_ratio} "
            f"world_size={accelerator.num_processes} dropout={drop_probs}", flush=True,
        )
    dataloader = DataLoader(
        items, batch_size=1, sampler=sampler, collate_fn=partial(single_sample, probabilities=drop_probs),
        num_workers=args.num_workers,
    )

    pipe = QwenImage21Pipeline.from_pretrained(
        model_dir=args.model_dir,
        device=accelerator.device,
        torch_dtype=dtype,
        cpu_offload=False,
        load_text_encoder=False,
        load_vae=False,
    )
    pipe.scheduler.set_timesteps(1000, training=True)
    inner_dim = pipe.dit.inner_dim

    if args.preset_lora is not None:
        fuse_lora(
            pipe.dit,
            args.preset_lora,
            alpha=args.preset_lora_alpha,
            verbose=accelerator.is_main_process,
        )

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

    direction_encoder = DirectionEncoder(
        inner_dim=inner_dim,
        max_directions=args.max_directions,
        name_dim=name_dim,
    )
    if args.direction_checkpoint is not None:
        encoder_state = load_state_dict(args.direction_checkpoint, device="cpu")
        if "name_projection.1.weight" not in encoder_state:
            raise ValueError("Legacy geometry-only encoder. Start with a fresh semantic DirectionEncoder.")
        direction_encoder.load_state_dict(encoder_state, strict=True)
    direction_encoder.to(device=accelerator.device, dtype=torch.float32)
    direction_encoder.train()
    pipe.direction_encoder = direction_encoder

    lora_params = [param for param in pipe.dit.parameters() if param.requires_grad]
    encoder_params = [param for param in direction_encoder.parameters() if param.requires_grad]
    if accelerator.is_main_process:
        print(
            f"Trainable params: dit={sum(p.numel() for p in lora_params):,} "
            f"direction_encoder={sum(p.numel() for p in encoder_params):,}",
            flush=True,
        )

    optimizer = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": args.learning_rate, "weight_decay": args.weight_decay},
            {
                "params": encoder_params,
                "lr": args.encoder_learning_rate,
                "weight_decay": args.encoder_weight_decay,
            },
        ],
        lr=args.learning_rate,
    )

    pipe.dit, pipe.direction_encoder, optimizer, dataloader = accelerator.prepare(
        pipe.dit, direction_encoder, optimizer, dataloader
    )
    direction_encoder = pipe.direction_encoder

    if args.seed is not None:
        # Keep the global sampler identical, but draw different timestep/noise per rank.
        accelerate.utils.set_seed(args.seed, device_specific=True)
    global_step = 0
    stop_training = False
    for epoch in range(args.num_epochs):
        sampler.set_epoch(epoch)
        stats = {task: [0, 0.0] + [0] * len(CONDITIONS) for task in sampler.groups}
        progress = tqdm(
            dataloader,
            disable=not accelerator.is_main_process,
            desc=f"Epoch {epoch + 1}/{args.num_epochs}",
        )
        for sample in progress:
            with accelerator.accumulate(pipe.dit, direction_encoder):
                target_latents = sample["target_latents"].unsqueeze(0).to(
                    device=accelerator.device, dtype=dtype
                )
                edit_latents = [
                    latent.unsqueeze(0).to(device=accelerator.device, dtype=dtype)
                    for latent in sample["edit_latents"]
                ]
                prompt_embeds = sample["prompt_embeds"].unsqueeze(0).to(
                    device=accelerator.device, dtype=dtype
                )
                edit_image_pad_mask = sample["edit_image_pad_mask"].unsqueeze(0).to(
                    device=accelerator.device
                )
                direction_coords = sample["direction_coords"].unsqueeze(0).to(
                    device=accelerator.device
                )
                direction_mask = sample["direction_mask"].unsqueeze(0).to(
                    device=accelerator.device
                )

                tokens, spatial, gates = direction_encoder(
                    direction_coords,
                    direction_mask,
                    target_latents.shape[2],
                    target_latents.shape[3],
                    sample["direction_names"].unsqueeze(0).to(device=accelerator.device),
                )
                tokens = tokens.to(dtype=dtype)
                spatial = spatial.to(dtype=dtype)

                loss = pipe.compute_training_loss_from_conditioning(
                    input_latents=target_latents,
                    prompt_embeds=prompt_embeds,
                    prompt_embeds_mask=(
                        sample["prompt_embeds_mask"].unsqueeze(0).to(accelerator.device)
                        if sample.get("prompt_embeds_mask") is not None else None
                    ),
                    edit_image_pad_mask=edit_image_pad_mask,
                    edit_latents=edit_latents,
                    direction_tokens=tokens,
                    direction_tokens_mask=direction_mask,
                    direction_spatial=spatial,
                    direction_gates=gates,
                    use_gradient_checkpointing=args.use_gradient_checkpointing,
                    use_gradient_checkpointing_offload=args.use_gradient_checkpointing_offload,
                    use_flex_attention=not args.no_flex_attention,
                )
                accelerator.backward(loss)
                if accelerator.sync_gradients and args.max_grad_norm > 0:
                    accelerator.clip_grad_norm_(lora_params + encoder_params, args.max_grad_norm)
                optimizer.step()
                optimizer.zero_grad()

            loss_value = loss.detach().float().item()
            task = sample["task"]
            stats[task][0] += 1
            stats[task][1] += loss_value
            for i, name in enumerate(CONDITIONS, start=2):
                stats[task][i] += name in sample["dropped"]
            if not accelerator.sync_gradients:
                continue
            global_step += 1
            if accelerator.is_main_process:
                progress.set_postfix(loss=f"{loss_value:.4f}", step=global_step)
                if args.log_steps and global_step % args.log_steps == 0:
                    has_direction = sample["has_direction"]
                    has_direction = (
                        bool(has_direction.item()) if hasattr(has_direction, "item") else bool(has_direction)
                    )
                    print(
                        f"epoch={epoch} step={global_step} loss={loss_value:.4f} "
                        f"task={task} has_dir={has_direction} dropped={sample['dropped']}",
                        flush=True,
                    )

            if args.save_steps is not None and global_step % args.save_steps == 0:
                save_checkpoint(accelerator, pipe, args.output_dir, f"step-{global_step}", args.mode)

            if args.max_steps is not None and global_step >= args.max_steps:
                stop_training = True
                break

        totals = accelerator.reduce(
            torch.tensor(list(stats.values()), dtype=torch.float64, device=accelerator.device),
            reduction="sum",
        )
        if accelerator.is_main_process:
            report = {"epoch": epoch, "step": global_step}
            for task, (count, total, *dropped) in zip(stats, totals.tolist()):
                report[task] = {
                    "samples": int(count), "mean_loss": total / count if count else None,
                    "dropped": dict(zip(CONDITIONS, map(int, dropped))),
                }
            print(f"Global epoch stats: {report}", flush=True)
            with open(os.path.join(args.output_dir, f"stats-epoch-{epoch}.json"), "w", encoding="utf-8") as handle:
                json.dump(report, handle, indent=2)
        if not stop_training:
            save_checkpoint(accelerator, pipe, args.output_dir, f"epoch-{epoch}", args.mode)

        if stop_training:
            break

    save_checkpoint(accelerator, pipe, args.output_dir, "final", args.mode)
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        print("Training complete.", flush=True)
    accelerator.end_training()


if __name__ == "__main__":
    main()
