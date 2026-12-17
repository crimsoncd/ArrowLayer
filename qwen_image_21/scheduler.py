import math
import os

import torch

from .weights import load_init_config


class QwenImage21FlowMatchScheduler:
    """Flow-matching Euler discrete scheduler with dynamic exponential shifting for Qwen-Image-2.1."""

    def __init__(
        self,
        num_train_timesteps: int = 1000,
        base_image_seq_len: int = 256,
        max_image_seq_len: int = 8192,
        base_shift: float = 0.5,
        max_shift: float = 0.9,
        shift_terminal: float = 0.02,
    ):
        self.num_train_timesteps = num_train_timesteps
        self.base_image_seq_len = base_image_seq_len
        self.max_image_seq_len = max_image_seq_len
        self.base_shift = base_shift
        self.max_shift = max_shift
        self.shift_terminal = shift_terminal
        self.sigmas: torch.Tensor | None = None
        self.timesteps: torch.Tensor | None = None
        self.linear_timesteps_weights: torch.Tensor | None = None
        self.training: bool = False

    @classmethod
    def from_pretrained(cls, pretrained_path: str | os.PathLike) -> "QwenImage21FlowMatchScheduler":
        """Load scheduler configuration from a local scheduler directory."""
        config = load_init_config(pretrained_path, cls, filename="scheduler_config.json")
        return cls(**config)

    def calculate_shift(self, image_seq_len: int) -> float:
        m = (self.max_shift - self.base_shift) / (self.max_image_seq_len - self.base_image_seq_len)
        b = self.base_shift - m * self.base_image_seq_len
        return float(image_seq_len * m + b)

    def _compute_training_weights(self) -> torch.Tensor:
        steps = self.num_train_timesteps
        x = self.sigmas * steps
        y = torch.exp(-2.0 * ((x - steps / 2.0) / steps) ** 2)
        y_shifted = y - y.min()
        weights = y_shifted * (steps / y_shifted.sum())
        if len(self.timesteps) != steps:
            weights = weights * (len(self.timesteps) / steps)
            weights = weights + weights[1]
        return weights

    def set_timesteps(
        self,
        num_inference_steps: int = 40,
        denoising_strength: float = 1.0,
        exponential_shift_mu: float | None = None,
        dynamic_shift_len: int | None = None,
        training: bool = False,
    ) -> None:
        sigma_min = 0.0
        sigma_max = 1.0
        sigma_start = sigma_min + (sigma_max - sigma_min) * denoising_strength
        sigmas = torch.linspace(sigma_start, sigma_min, num_inference_steps + 1)[:-1]

        if exponential_shift_mu is not None:
            mu = exponential_shift_mu
        elif dynamic_shift_len is not None:
            mu = self.calculate_shift(dynamic_shift_len)
        else:
            mu = 0.8

        sigmas = math.exp(mu) / (math.exp(mu) + (1.0 / sigmas - 1.0))

        if self.shift_terminal is not None and self.shift_terminal > 0:
            one_minus_z = 1.0 - sigmas
            scale_factor = one_minus_z[-1] / (1.0 - self.shift_terminal)
            sigmas = 1.0 - (one_minus_z / scale_factor)

        self.sigmas = sigmas
        self.timesteps = sigmas * self.num_train_timesteps
        self.training = training
        if training:
            self.linear_timesteps_weights = self._compute_training_weights()
        else:
            self.linear_timesteps_weights = None

    def _timestep_index(self, timestep: float | torch.Tensor) -> int:
        if isinstance(timestep, torch.Tensor):
            timestep = timestep.to(device=self.timesteps.device)
        return int(torch.argmin((self.timesteps - timestep).abs()).item())

    def step(
        self,
        model_output: torch.Tensor,
        timestep: float | torch.Tensor,
        sample: torch.Tensor,
        to_final: bool = False,
    ) -> torch.Tensor:
        timestep_id = self._timestep_index(timestep)
        sigma = self.sigmas[timestep_id]
        if to_final or timestep_id + 1 >= len(self.timesteps):
            sigma_next = 0.0
        else:
            sigma_next = self.sigmas[timestep_id + 1]
        return sample + model_output * (sigma_next - sigma)

    def add_noise(
        self,
        original_samples: torch.Tensor,
        noise: torch.Tensor,
        timestep: float | torch.Tensor,
    ) -> torch.Tensor:
        timestep_id = self._timestep_index(timestep)
        sigma = self.sigmas[timestep_id]
        return (1.0 - sigma) * original_samples + sigma * noise

    @staticmethod
    def training_target(sample: torch.Tensor, noise: torch.Tensor, timestep: float | torch.Tensor | None = None) -> torch.Tensor:
        del timestep
        return noise - sample

    def training_weight(self, timestep: float | torch.Tensor) -> torch.Tensor:
        timestep_id = self._timestep_index(timestep)
        return self.linear_timesteps_weights[timestep_id]

