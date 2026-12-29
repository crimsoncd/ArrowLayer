import glob
import inspect
import json
import os
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def resolve_weight_files(path_or_pattern: str | os.PathLike | list[str] | tuple[str, ...]) -> list[str]:
    """Resolve a file path, directory, glob pattern, or list of paths into sorted weight files."""
    if isinstance(path_or_pattern, (list, tuple)):
        files: list[str] = []
        for item in path_or_pattern:
            files.extend(resolve_weight_files(item))
        return files

    path_str = os.fspath(path_or_pattern)
    if os.path.isdir(path_str):
        files = sorted(glob.glob(os.path.join(path_str, "*.safetensors")))
        if not files:
            files = sorted(glob.glob(os.path.join(path_str, "*.bin")))
    elif os.path.isfile(path_str):
        files = [path_str]
    else:
        files = sorted(glob.glob(path_str))

    if not files:
        raise FileNotFoundError(f"No weight files matched: {path_str}")
    return files


def load_state_dict(
    path_or_pattern: str | os.PathLike | list[str] | tuple[str, ...],
    dtype: torch.dtype | None = None,
    device: str | torch.device = "cpu",
) -> dict[str, torch.Tensor]:
    """Load tensors from one or more `.safetensors` or PyTorch checkpoint files."""
    files = resolve_weight_files(path_or_pattern)
    state_dict: dict[str, torch.Tensor] = {}
    # Accelerate may report cpu:0 under DDP. Both loaders require plain cpu.
    if torch.device(device).type == "cpu":
        device = "cpu"
    device_str = str(device)

    for file_path in files:
        if file_path.endswith(".safetensors"):
            with safe_open(file_path, framework="pt", device=device_str) as reader:
                for key in reader.keys():
                    tensor = reader.get_tensor(key)
                    if dtype is not None and tensor.is_floating_point():
                        tensor = tensor.to(dtype)
                    state_dict[key] = tensor
        else:
            ckpt = torch.load(file_path, map_location=device, weights_only=True)
            if isinstance(ckpt, dict) and len(ckpt) == 1:
                for wrapper_key in ("state_dict", "module", "model_state"):
                    if wrapper_key in ckpt and isinstance(ckpt[wrapper_key], dict):
                        ckpt = ckpt[wrapper_key]
                        break
            for key, tensor in ckpt.items():
                if isinstance(tensor, torch.Tensor) and dtype is not None and tensor.is_floating_point():
                    tensor = tensor.to(dtype)
                state_dict[key] = tensor

    return state_dict


def save_safetensors(state_dict: dict[str, torch.Tensor], path: str | os.PathLike) -> None:
    """Save a state dict to a `.safetensors` file, ensuring contiguous CPU tensors."""
    out_path = os.fspath(path)
    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    cpu_state_dict = {
        key: tensor.detach().cpu().contiguous()
        for key, tensor in state_dict.items()
    }
    save_file(cpu_state_dict, out_path)


def load_init_config(
    dir_path: str | os.PathLike,
    cls: type[Any],
    filename: str = "config.json",
) -> dict[str, Any]:
    """Load `config.json` from a directory and keep only kwargs accepted by `cls.__init__`."""
    path_str = os.fspath(dir_path)
    if not os.path.isdir(path_str):
        return {}
    config_path = os.path.join(path_str, filename)
    if not os.path.isfile(config_path):
        return {}

    with open(config_path, "r", encoding="utf-8") as handle:
        raw_config = json.load(handle)

    valid_params = set(inspect.signature(cls.__init__).parameters.keys()) - {"self"}
    return {key: value for key, value in raw_config.items() if key in valid_params}

