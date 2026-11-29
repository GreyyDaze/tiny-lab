"""DPS-style guided sampling: inject critic gradient at each denoising step."""

from __future__ import annotations

import torch

from ..config import Config
from ..critic import TinyCritic
from ..data import Object
from ..models.toy_diffusion import Diffusion
from ..verifiers import score_image
from .common import make_noise


def dps_search(cfg: Config, diffusion: Diffusion, model: torch.nn.Module,
               critic: TinyCritic, cond: torch.Tensor,
               objects: list[Object], seed: int) -> tuple[torch.Tensor, float]:
    def guide(predicted: torch.Tensor, t: torch.Tensor,
              condition: torch.Tensor) -> torch.Tensor:
        logits = critic(predicted, condition)
        return -torch.sigmoid(logits).mean()

    best_image: torch.Tensor | None = None
    best_score = float("-inf")
    for index in range(cfg.dps_candidates):
        noise = make_noise(cfg, diffusion, seed + index).detach().requires_grad_(True)
        image = diffusion.sample(
            cond, model=model, noise=noise,
            step_guide=guide, guide_lr=cfg.dps_lr,
        )
        score = score_image(cfg, image.detach()[0], objects)
        if score > best_score:
            best_image, best_score = image.detach(), score
    if best_image is None:  # pragma: no cover
        raise RuntimeError("DPS produced no image")
    return best_image, best_score
