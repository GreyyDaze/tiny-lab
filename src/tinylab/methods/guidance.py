"""Guidance-scale search: tune classifier-free guidance per prompt."""

from __future__ import annotations

import torch

from ..config import Config
from ..data import Object, verify
from ..models.toy_diffusion import Diffusion
from .common import make_noise


def guidance_search(cfg: Config, diffusion: Diffusion, model: torch.nn.Module,
                    cond: torch.Tensor, objects: list[Object],
                    seed: int) -> tuple[torch.Tensor, float]:
    best_image: torch.Tensor | None = None
    best_score = float("-inf")
    for index, scale in enumerate(cfg.guidance_scales):
        noise = make_noise(cfg, diffusion, seed + index)
        image = diffusion.sample(
            cond, model=model, noise=noise, guidance_scale=scale
        )
        score = verify(image[0], objects, cfg.image_size)
        if score > best_score:
            best_image, best_score = image, score
    if best_image is None:  # pragma: no cover
        raise RuntimeError("Guidance search produced no image")
    return best_image, best_score
