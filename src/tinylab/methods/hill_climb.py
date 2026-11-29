"""Shared (1+1) evolution loop used by plain evolution and island runs."""

from __future__ import annotations

from typing import Any

import torch

from ..config import Config
from ..data import Object
from ..models.toy_diffusion import Diffusion
from ..verifiers import score_image
from .common import make_noise


def hill_climb(cfg: Config, diffusion: Diffusion, model: torch.nn.Module,
               cond: torch.Tensor, objects: list[Object], seed: int,
               keep_elites: int = 0) -> dict[str, Any]:
    """Mutate the best noise; optionally remember the top latents."""
    noise = make_noise(cfg, diffusion, seed)
    image = diffusion.sample(cond, model=model, noise=noise)
    best_score = score_image(cfg, image[0], objects)
    best_image, best_noise = image, noise.clone()
    elites: list[tuple[float, torch.Tensor]] = [(best_score, best_noise.clone())]

    for index in range(cfg.evolution_iterations):
        torch.manual_seed(seed + 100 + index)
        candidate = best_noise + cfg.evolution_sigma * torch.randn_like(best_noise)
        image = diffusion.sample(cond, model=model, noise=candidate)
        score = score_image(cfg, image[0], objects)
        if score > best_score:
            best_score, best_image, best_noise = score, image, candidate.clone()
        elites.append((score, candidate.clone()))

    elites.sort(key=lambda item: item[0], reverse=True)
    return {
        "image": best_image,
        "score": best_score,
        "noise": best_noise,
        "elites": elites[:keep_elites],
    }
