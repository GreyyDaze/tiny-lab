"""Guidance-scale search: tune classifier-free guidance per prompt."""

from __future__ import annotations

import torch

from ..config import Config
from ..data import Object
from ..models.toy_diffusion import Diffusion
from ..verifiers import score_image
from .common import make_noise


def guidance_search(cfg: Config, diffusion: Diffusion, model: torch.nn.Module,
                    cond: torch.Tensor, objects: list[Object],
                    seed: int) -> tuple[torch.Tensor, float]:
    if cfg.guidance_candidates > 0:
        step = (
            (cfg.guidance_end - cfg.guidance_start) / max(1, cfg.guidance_candidates - 1)
            if cfg.guidance_end > cfg.guidance_start
            else cfg.guidance_step
        )
        scales = [
            cfg.guidance_start + step * index
            for index in range(cfg.guidance_candidates)
        ]
    else:
        scales = list(cfg.guidance_scales)
    best_image: torch.Tensor | None = None
    best_score = float("-inf")
    for index, scale in enumerate(scales):
        noise = make_noise(cfg, diffusion, seed + index)
        image = diffusion.sample(
            cond, model=model, noise=noise, guidance_scale=scale
        )
        score = score_image(cfg, image[0], objects)
        if score > best_score:
            best_image, best_score = image, score
    if best_image is None:  # pragma: no cover
        raise RuntimeError("Guidance search produced no image")
    return best_image, best_score
