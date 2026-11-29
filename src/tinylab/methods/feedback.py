"""Feedback Evolution (FE): adaptive proposal distribution, same sample budget.

The step size and search direction are updated from actual verifier feedback
instead of a fixed sigma or a blind annealing schedule.
"""

from __future__ import annotations

import math

import torch

from ..config import Config
from ..data import Object
from ..models.toy_diffusion import Diffusion
from ..verifiers import score_image
from .common import make_noise


def feedback_evolution(cfg: Config, diffusion: Diffusion,
                       model: torch.nn.Module, cond: torch.Tensor,
                       objects: list[Object], seed: int) -> tuple[torch.Tensor, float]:
    best_noise = make_noise(cfg, diffusion, seed)
    image = diffusion.sample(cond, model=model, noise=best_noise)
    best_score = score_image(cfg, image[0], objects)
    best_image = image

    velocity = torch.zeros_like(best_noise)
    sigma = cfg.evolution_sigma

    for index in range(cfg.evolution_iterations):
        torch.manual_seed(seed + 100 + index)
        noise = torch.randn_like(best_noise)
        velocity_rms = float(velocity.pow(2).mean().sqrt().item())
        scale = 1.0 / math.sqrt(1.0 + velocity_rms**2)
        direction = (velocity + noise) * scale
        candidate = best_noise + sigma * direction

        image = diffusion.sample(cond, model=model, noise=candidate)
        score = score_image(cfg, image[0], objects)
        if score > best_score:
            best_score, best_image, best_noise = score, image, candidate.clone()
            velocity = (
                cfg.fe_momentum * velocity + (1.0 - cfg.fe_momentum) * direction
            )
            sigma = min(sigma * (1.0 + cfg.fe_success_boost), cfg.fe_sigma_max)
        else:
            velocity = velocity * cfg.fe_velocity_damp
            sigma = max(sigma * (1.0 - cfg.fe_fail_shrink), cfg.fe_sigma_min)

    return best_image, best_score
