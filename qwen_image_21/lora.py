import os

import torch
import torch.nn as nn

from .weights import load_state_dict


def auto_detect_lora_target_modules(model: nn.Module, min_dim: int = 512) -> list[str]:
    """Detect all large Linear layers inside repeated `nn.ModuleList` blocks (matching DiffSynth)."""
    target_modules: list[str] = []

    def _collect(module: nn.Module, in_block_list: bool, prefix: str) -> None:
        if in_block_list:
            for name, submod in module.named_modules():
                full_name = f"{prefix}.{name}" if prefix and name else (prefix or name)
                if isinstance(submod, nn.Linear) and min(submod.in_features, submod.out_features) >= min_dim:
                    target_modules.append(full_name)
        else:
            for name, child in module.named_children():
                full_name = f"{prefix}.{name}" if prefix else name
                is_block_list = isinstance(child, nn.ModuleList) and len(child) > 1
                _collect(child, in_block_list=is_block_list, prefix=full_name)

    _collect(model, in_block_list=False, prefix="")
    return target_modules


def _strip_dit_prefix(name: str) -> str:
    for prefix in ("pipe.dit.", "dit.", "diffusion_model."):
        if name.startswith(prefix):
            return name[len(prefix) :]
    return name


def normalize_lora_state_dict(
    state_dict: dict[str, torch.Tensor], *, training_model: nn.Module | None = None,
) -> dict[str, torch.Tensor]:
    """Normalize DiffSynth/PEFT/Kohya LoRA keys to `{target_module}.lora_{A,B}.weight`."""
    normalized: dict[str, torch.Tensor] = {}
    for key in state_dict:
        if ".lora_up." in key:
            a_token, b_token = "lora_down", "lora_up"
        else:
            a_token, b_token = "lora_A", "lora_B"

        if b_token not in key:
            continue

        parts = key.split(".")
        b_idx = parts.index(b_token)
        # Drop adapter name token if present (e.g. `lora_B.default.weight`).
        if len(parts) > b_idx + 2:
            parts.pop(b_idx + 1)
        parts.pop(b_idx)
        if parts and parts[0] in ("pipe", "dit", "diffusion_model"):
            if len(parts) > 1 and parts[0] == "pipe" and parts[1] == "dit":
                parts = parts[2:]
            else:
                parts = parts[1:]
        if parts and parts[-1] == "weight":
            parts.pop(-1)
        target_name = _strip_dit_prefix(".".join(parts))

        a_key = key.replace(b_token, a_token)
        if a_key not in state_dict:
            raise KeyError(f"Missing paired LoRA down/A key '{a_key}' for '{key}'.")

        weight_up = state_dict[key]
        weight_down = state_dict[a_key]

        alpha_key = key.replace(f"{b_token}.weight", "alpha").replace(f"{b_token}.default.weight", "alpha")
        if alpha_key != key and alpha_key in state_dict:
            # Fusion needs the full scale. PEFT already applies its own scale on resume.
            scale = float(state_dict[alpha_key]) / weight_down.shape[0]
            if training_model is not None:
                target_scale = training_model.get_submodule(target_name).scaling["default"]
                if target_scale == 0:
                    raise ValueError("Cannot resume LoRA with zero target scaling.")
                scale /= target_scale
            if scale != 1:
                weight_down = weight_down.float() * scale

        normalized[f"{target_name}.lora_B.weight"] = weight_up
        normalized[f"{target_name}.lora_A.weight"] = weight_down
    return normalized


def _resolve_lora_state_dict(
    lora_path_or_state_dict: str | os.PathLike | dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    if isinstance(lora_path_or_state_dict, dict):
        return lora_path_or_state_dict
    return load_state_dict(lora_path_or_state_dict, device="cpu")


def fuse_lora(
    model: nn.Module,
    lora_path_or_state_dict: str | os.PathLike | dict[str, torch.Tensor],
    alpha: float = 1.0,
    verbose: bool = True,
) -> int:
    """Merge a LoRA checkpoint permanently into `model` weights in-place."""
    raw_sd = _resolve_lora_state_dict(lora_path_or_state_dict)
    lora_sd = normalize_lora_state_dict(raw_sd)
    layer_names = {k[: -len(".lora_B.weight")] for k in lora_sd if k.endswith(".lora_B.weight")}

    updated = 0
    for name, module in model.named_modules():
        if name not in layer_names:
            continue
        if not hasattr(module, "weight") or module.weight is None:
            continue
        target_device = module.weight.device
        weight_up = lora_sd[f"{name}.lora_B.weight"].to(device=target_device, dtype=torch.float32)
        weight_down = lora_sd[f"{name}.lora_A.weight"].to(device=target_device, dtype=torch.float32)
        if weight_up.ndim == 4:
            delta = torch.mm(weight_up.flatten(1), weight_down.flatten(1)).mul_(alpha)
            delta = delta.view_as(module.weight)
        else:
            delta = torch.mm(weight_up, weight_down).mul_(alpha)
        with torch.no_grad():
            module.weight.copy_(delta.add_(module.weight))
        del delta
        updated += 1

    if verbose:
        print(f"Fused LoRA into {updated} layers (alpha={alpha}).")
    if updated == 0 and len(layer_names) > 0:
        raise RuntimeError(
            f"No model layers matched the {len(layer_names)} LoRA layers in checkpoint."
        )
    return updated


def inject_lora(
    model: nn.Module,
    rank: int = 32,
    alpha: float | None = None,
    target_modules: list[str] | str | None = None,
    upcast_dtype: torch.dtype | None = torch.float32,
) -> nn.Module:
    """Inject trainable PEFT LoRA adapters into `model` and freeze base parameters."""
    from peft import LoraConfig, inject_adapter_in_model

    if alpha is None:
        alpha = rank
    if target_modules is None or target_modules == "":
        resolved_targets: list[str] | str = auto_detect_lora_target_modules(model)
    elif isinstance(target_modules, str):
        parts = [item.strip() for item in target_modules.split(",") if item.strip()]
        resolved_targets = parts[0] if len(parts) == 1 else parts
    elif isinstance(target_modules, list) and len(target_modules) == 1:
        resolved_targets = target_modules[0]
    else:
        resolved_targets = target_modules

    model.requires_grad_(False)
    lora_config = LoraConfig(r=rank, lora_alpha=alpha, target_modules=resolved_targets)
    model = inject_adapter_in_model(lora_config, model)

    for name, param in model.named_parameters():
        is_lora = "lora_" in name
        param.requires_grad_(is_lora)
        if is_lora and upcast_dtype is not None:
            param.data = param.data.to(upcast_dtype)

    return model


def load_lora_for_training(
    model: nn.Module,
    lora_path_or_state_dict: str | os.PathLike | dict[str, torch.Tensor],
) -> tuple[list[str], list[str]]:
    """Load an existing LoRA checkpoint into a PEFT-injected model to resume training."""
    raw_sd = _resolve_lora_state_dict(lora_path_or_state_dict)
    normalized = normalize_lora_state_dict(raw_sd, training_model=model)
    peft_sd = {
        key.replace(".lora_A.weight", ".lora_A.default.weight").replace(".lora_B.weight", ".lora_B.default.weight"): value
        for key, value in normalized.items()
    }
    result = model.load_state_dict(peft_sd, strict=False)
    if result.unexpected_keys:
        print(f"Warning: unexpected keys while loading LoRA checkpoint: {result.unexpected_keys}")
    return result.missing_keys, result.unexpected_keys


def extract_trainable_state_dict(
    model: nn.Module,
    remove_prefix: str | None = None,
) -> dict[str, torch.Tensor]:
    """Return a CPU-ready state dict containing only `requires_grad` parameters."""
    trainable_names = {name for name, param in model.named_parameters() if param.requires_grad}
    state_dict = model.state_dict()
    extracted: dict[str, torch.Tensor] = {}
    for name, tensor in state_dict.items():
        if name not in trainable_names:
            continue
        out_name = name[len(remove_prefix) :] if (remove_prefix and name.startswith(remove_prefix)) else name
        extracted[out_name] = tensor
        suffix = ".lora_A.default.weight"
        if name.endswith(suffix):
            layer = model.get_submodule(name.removesuffix(suffix))
            alpha = layer.lora_alpha["default"]
            extracted[out_name.removesuffix(suffix) + ".alpha"] = torch.tensor(alpha, dtype=torch.float32)
    return extracted

