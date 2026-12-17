import json
import math
import warnings
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

MAX_DIRECTIONS = 8
DIRECTION_CACHE_VERSION = 2


def parse_directions(direction: Any) -> list[tuple[str, tuple[float, float], tuple[float, float]]]:
    """Parse metadata direction entries into `(name, tail, head)` tuples."""
    if direction is None or direction == "":
        return []
    if isinstance(direction, str):
        direction = json.loads(direction)
    if isinstance(direction, dict):
        if "direction" in direction and isinstance(direction["direction"], list):
            direction = direction["direction"]
        else:
            direction = [direction]
    if not isinstance(direction, (list, tuple)):
        raise TypeError(f"Unsupported direction type: {type(direction).__name__}")

    parsed: list[tuple[str, tuple[float, float], tuple[float, float]]] = []
    for item in direction:
        if not isinstance(item, dict):
            continue
        for name, pair in item.items():
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                continue
            tail, head = pair
            if not isinstance(tail, (list, tuple)) or not isinstance(head, (list, tuple)):
                continue
            if len(tail) != 2 or len(head) != 2:
                continue
            parsed.append(
                (
                    str(name),
                    (float(tail[0]), float(tail[1])),
                    (float(head[0]), float(head[1])),
                )
            )
    # The prompt and causal prefix must be identical for all permutations,
    # including ties between two arrows with the same object name.
    return sorted(parsed)


def direction_entries(direction: Any, limit: int = MAX_DIRECTIONS):
    """Use the same canonical subset for text, names and geometry."""
    entries = parse_directions(direction)
    if len(entries) > limit:
        warnings.warn(f"Using the first {limit} of {len(entries)} sorted directions.", stacklevel=2)
    return entries[:limit]


def _orientation_label(dx: float, dy: float) -> str:
    labels = ["right", "down-right", "down", "down-left", "left", "up-left", "up", "up-right"]
    angle = math.degrees(math.atan2(dy, dx))
    index = int(((angle + 360.0 + 22.5) % 360.0) // 45.0)
    return labels[index % len(labels)]


def augment_prompt_with_direction(prompt: str, direction: Any) -> str:
    """Append a textual direction description to the prompt."""
    if direction is None:
        return prompt or ""
    entries = direction_entries(direction)
    if not entries:
        suffix = (
            "\n\nDirection information: none. "
            "This layer contains no directed object or limb; do not invent an orientation."
        )
    else:
        lines = [
            "Direction information (canvas coordinates normalized to 0-1000, tail = origin, head = tip; y increases downward):"
        ]
        for name, (tx, ty), (hx, hy) in entries:
            label = _orientation_label(hx - tx, hy - ty)
            lines.append(
                f"- {name}: tail ({tx:.1f}, {ty:.1f}) -> head ({hx:.1f}, {hy:.1f}), pointing {label}."
            )
        suffix = "\n\n" + "\n".join(lines)
    return (prompt or "") + suffix


def direction_to_tensors(
    direction: Any,
    max_directions: int = MAX_DIRECTIONS,
    device: str | torch.device = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert direction metadata to `[1, K, 4]` normalized coordinates and `[1, K]` mask."""
    entries = direction_entries(direction, max_directions)
    coords = torch.zeros((1, max_directions, 4), dtype=torch.float32, device=device)
    mask = torch.zeros((1, max_directions), dtype=torch.bool, device=device)
    for index, (_name, (tx, ty), (hx, hy)) in enumerate(entries):
        coords[0, index] = torch.tensor(
            [tx / 1000.0, ty / 1000.0, hx / 1000.0, hy / 1000.0],
            dtype=torch.float32,
            device=device,
        ).clamp(0.0, 1.0)
        mask[0, index] = True
    return coords, mask


def _fourier_encode(coords: torch.Tensor, num_frequencies: int) -> torch.Tensor:
    frequencies = (2.0 ** torch.arange(num_frequencies, device=coords.device, dtype=coords.dtype)) * math.pi
    angles = coords.unsqueeze(-1) * frequencies
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1).flatten(-2)


def _token_features(coords: torch.Tensor, num_frequencies: int) -> torch.Tensor:
    tx, ty, hx, hy = coords.unbind(dim=-1)
    dx = hx - tx
    dy = hy - ty
    cx = 0.5 * (tx + hx)
    cy = 0.5 * (ty + hy)
    length = torch.sqrt(dx * dx + dy * dy).clamp_min(1e-4)
    ux = dx / length
    uy = dy / length
    angle = torch.atan2(dy, dx)
    derived = torch.stack(
        [dx, dy, cx, cy, length, ux, uy, torch.sin(angle), torch.cos(angle)],
        dim=-1,
    )
    fourier = _fourier_encode(coords, num_frequencies)
    return torch.cat([coords, fourier, derived], dim=-1)


def _spatial_features(
    coords: torch.Tensor,
    latent_height: int,
    latent_width: int,
) -> torch.Tensor:
    device = coords.device
    dtype = coords.dtype
    batch_size, num_directions, _ = coords.shape

    grid_y = (torch.arange(latent_height, device=device, dtype=dtype) + 0.5) / latent_height
    grid_x = (torch.arange(latent_width, device=device, dtype=dtype) + 0.5) / latent_width
    px = grid_x.view(1, 1, 1, latent_width).expand(1, 1, latent_height, latent_width)
    py = grid_y.view(1, 1, latent_height, 1).expand(1, 1, latent_height, latent_width)

    tx, ty, hx, hy = coords.unbind(dim=-1)
    tx = tx.view(batch_size, num_directions, 1, 1)
    ty = ty.view(batch_size, num_directions, 1, 1)
    hx = hx.view(batch_size, num_directions, 1, 1)
    hy = hy.view(batch_size, num_directions, 1, 1)

    dx = hx - tx
    dy = hy - ty
    length = torch.sqrt(dx * dx + dy * dy).clamp_min(1e-4)
    ux = dx / length
    uy = dy / length

    rx = px - tx
    ry = py - ty
    along = (rx * ux + ry * uy) / length
    perp = (-rx * uy + ry * ux) / length
    dist_tail = torch.sqrt(rx * rx + ry * ry)
    dist_head = torch.sqrt((px - hx) ** 2 + (py - hy) ** 2)

    gauss_tail = torch.exp(-(dist_tail**2) / (2.0 * 0.08**2))
    gauss_head = torch.exp(-(dist_head**2) / (2.0 * 0.08**2))
    gauss_line = torch.exp(-(perp**2) / (2.0 * 0.09**2)) * torch.exp(
        -((along - 0.5) ** 2) / (2.0 * 0.55**2)
    )

    features = torch.stack(
        [
            rx.clamp(-2.0, 2.0),
            ry.clamp(-2.0, 2.0),
            along.clamp(-2.0, 2.0),
            perp.clamp(-2.0, 2.0),
            dist_tail.clamp(0.0, 2.0),
            dist_head.clamp(0.0, 2.0),
            gauss_tail,
            gauss_head,
            gauss_line,
        ],
        dim=-1,
    )
    # Keep an explicit arrow axis until the shared per-arrow transformation.
    return features.flatten(2, 3).transpose(1, 2)  # [B, H*W, K, 9]


class DirectionEncoder(nn.Module):
    """Bind each frozen name embedding to its arrow, then pool local features as a set."""

    def __init__(
        self,
        inner_dim: int = 4096,
        max_directions: int = MAX_DIRECTIONS,
        token_hidden_dim: int = 512,
        spatial_hidden_dim: int = 128,
        num_frequencies: int = 4,
        name_dim: int = 4096,
    ) -> None:
        super().__init__()
        self.inner_dim = inner_dim
        self.max_directions = max_directions
        self.num_frequencies = num_frequencies
        self.name_dim = name_dim
        geometry_dim = 4 + 4 * 2 * num_frequencies + 9
        self.name_projection = nn.Sequential(
            nn.LayerNorm(name_dim, elementwise_affine=False),
            nn.Linear(name_dim, spatial_hidden_dim),
        )
        self.arrow_encoder = nn.Sequential(
            nn.Linear(geometry_dim + spatial_hidden_dim, token_hidden_dim),
            nn.SiLU(),
            nn.Linear(token_hidden_dim, token_hidden_dim),
            nn.LayerNorm(token_hidden_dim),
        )
        self.token_projection = nn.Linear(token_hidden_dim, inner_dim)
        self.local_geometry = nn.Linear(9, spatial_hidden_dim)
        self.local_context = nn.Linear(token_hidden_dim, spatial_hidden_dim, bias=False)
        self.spatial_encoder = nn.Sequential(
            nn.Linear(spatial_hidden_dim, token_hidden_dim),
            nn.SiLU(),
            nn.Linear(token_hidden_dim, inner_dim, bias=False),
        )
        self.token_scale = nn.Parameter(torch.tensor(4.5))
        # Per-depth RMS gains on a single shared map. Saved with the encoder.
        self.spatial_gates = nn.Parameter(torch.tensor([0.25, 0.025, 0.025, 0.025]))

    def forward(
        self,
        coords: torch.Tensor,
        mask: torch.Tensor,
        latent_height: int,
        latent_width: int,
        name_embeddings: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if name_embeddings.shape != (*mask.shape, self.name_dim) or coords.shape != (*mask.shape, 4):
            raise ValueError("Expected aligned [B,K,D] names, [B,K,4] coordinates and [B,K] mask.")
        coords = coords.to(self.token_scale)
        mask = mask.to(device=coords.device, dtype=torch.bool)
        names = self.name_projection(name_embeddings.to(coords))
        geometry = _token_features(coords, self.num_frequencies)
        arrows = self.arrow_encoder(torch.cat([geometry, names], dim=-1))
        tokens = F.normalize(self.token_projection(arrows), dim=-1) * math.sqrt(self.inner_dim)
        tokens = tokens * self.token_scale * mask.unsqueeze(-1)

        features = _spatial_features(coords, latent_height, latent_width)
        local = F.silu(self.local_geometry(features) + self.local_context(arrows)[:, None])
        # Gaussian endpoint and segment proximity, with a small global contribution.
        weights = (0.02 + features[..., 6:].sum(-1)) * mask[:, None]
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-6)
        pooled = (local * weights.unsqueeze(-1)).sum(dim=2)
        spatial = F.normalize(self.spatial_encoder(pooled), dim=-1) * math.sqrt(self.inner_dim)
        spatial = spatial * mask.any(dim=1)[:, None, None]
        return tokens, spatial, self.spatial_gates
