"""Reward-Tilted Particle Diffusion (RTPD) — our own method name.

Keep a population of particles during denoising. At block boundaries, score
them with a black-box verifier, resample good particles with replacement, add
jitter, and continue. No gradients through the sampler are required.
"""

from __future__ import annotations

import math

import torch

from ..config import Config
from ..data import Object
from ..models.toy_diffusion import Diffusion
from ..verifiers import score_image


def rtpd_search(cfg: Config, diffusion: Diffusion, model: torch.nn.Module,
                cond: torch.Tensor, objects: list[Object],
                seed: int) -> tuple[torch.Tensor, float]:
    count = cfg.rtpd_particles
    generator = torch.Generator(device="cpu").manual_seed(seed)
    shape = (count, cfg.channels, cfg.image_size, cfg.image_size)
    latents = torch.randn(shape, generator=generator, device="cpu").to(diffusion.device)
    batch_cond = cond.repeat(count, 1)
    block_size = math.ceil(cfg.timesteps / cfg.rtpd_blocks)

    best_image: torch.Tensor | None = None
    best_score = float("-inf")

    for block in range(cfg.rtpd_blocks):
        start = cfg.timesteps - 1 - block * block_size
        end = max(0, start - block_size + 1)
        latents, images = diffusion.denoise_segment(
            batch_cond, model, latents, start, end, return_x0=True
        )
        scores = [
            score_image(cfg, images[index], objects)
            for index in range(count)
        ]
        best_index = max(range(count), key=lambda index: scores[index])
        if scores[best_index] > best_score:
            best_score = scores[best_index]
            best_image = images[best_index].detach().clone()

        if block == cfg.rtpd_blocks - 1:
            break

        score_tensor = torch.tensor(scores, device=diffusion.device, dtype=torch.float32)
        weights = torch.softmax(score_tensor / cfg.rtpd_temperature, dim=0)
        jitter_generator = torch.Generator(device="cpu").manual_seed(seed + 100 + block)
        best_latent = latents[best_index].detach().clone()
        indices = torch.multinomial(weights, count, replacement=True)
        latents = latents[indices]
        latents[0] = best_latent
        latents = latents + cfg.rtpd_jitter * torch.randn(
            shape, generator=jitter_generator, device="cpu"
        ).to(diffusion.device)

    if best_image is None:  # pragma: no cover
        raise RuntimeError("RTPD produced no image")
    return best_image.unsqueeze(0), best_score
