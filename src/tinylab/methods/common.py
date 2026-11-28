"""Shared noise construction for generation methods."""

from __future__ import annotations

import torch

from ..config import Config
from ..models.toy_diffusion import Diffusion


def make_noise(cfg: Config, diffusion: Diffusion, seed: int) -> torch.Tensor:
    """Deterministic CPU-generated noise moved to the diffusion device."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    shape = (1, cfg.channels, cfg.image_size, cfg.image_size)
    return torch.randn(shape, generator=generator, device="cpu").to(diffusion.device)
