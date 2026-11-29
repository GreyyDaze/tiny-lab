"""Latent memory bank: reuse successful latents from similar prompts."""

from __future__ import annotations

import numpy as np
import torch

from ..config import Config
from ..data import Object
from ..models.toy_diffusion import Diffusion
from ..verifiers import score_image
from .common import make_noise

_BANK: dict[tuple[float, ...], torch.Tensor] = {}


def _key(cond: torch.Tensor) -> tuple[float, ...]:
    return tuple(np.round(cond.detach().cpu().numpy().flatten(), 4))


def _cosine(first: tuple[float, ...], second: tuple[float, ...]) -> float:
    a = np.asarray(first, dtype=np.float32)
    b = np.asarray(second, dtype=np.float32)
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denominator == 0.0:
        return 0.0
    return float(np.dot(a, b) / denominator)


def memory_search(cfg: Config, diffusion: Diffusion, model: torch.nn.Module,
                  cond: torch.Tensor, objects: list[Object],
                  seed: int) -> tuple[torch.Tensor, float]:
    key = _key(cond)
    noise = None
    if _BANK:
        best_key = max(_BANK, key=lambda candidate: _cosine(key, candidate))
        if _cosine(key, best_key) >= cfg.memory_threshold:
            noise = _BANK[best_key].clone()
    if noise is None:
        noise = make_noise(cfg, diffusion, seed)

    image = diffusion.sample(cond, model=model, noise=noise)
    best_score = score_image(cfg, image[0], objects)
    best_noise, best_image = noise, image
    for index in range(cfg.evolution_iterations):
        generator = torch.Generator(device="cpu").manual_seed(seed + 100 + index)
        candidate = best_noise + cfg.evolution_sigma * torch.randn(
            best_noise.shape, generator=generator, device="cpu"
        ).to(best_noise.device)
        image = diffusion.sample(cond, model=model, noise=candidate)
        score = score_image(cfg, image[0], objects)
        if score > best_score:
            best_score, best_noise, best_image = score, candidate, image

    _BANK[key] = best_noise.detach().clone()
    return best_image, best_score


def clear_memory() -> None:
    """Reset the bank between independent experiments."""
    _BANK.clear()
