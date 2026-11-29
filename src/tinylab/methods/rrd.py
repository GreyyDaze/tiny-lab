"""Reward-Rewound Diffusion (RRD) — our own method name.

Trajectory memory: each particle remembers its own best latent. If its score
later drops, it rewinds to that earlier state instead of being discarded.
Variants v2/v3 add the best parts of RTPD (resampling + elitism) and a soft
rewind with a global best anchor.
"""

from __future__ import annotations

import math

import torch

from ..config import Config
from ..data import Object
from ..models.toy_diffusion import Diffusion
from ..verifiers import score_image
from .common import make_noise

VARIANTS = ("base", "v2", "v3")


def rrd_search(cfg: Config, diffusion: Diffusion, model: torch.nn.Module,
               cond: torch.Tensor, objects: list[Object], seed: int,
               variant: str = "base") -> tuple[torch.Tensor, float]:
    if variant not in VARIANTS:
        raise ValueError(f"Unknown RRD variant: {variant}")

    count = cfg.rrd_particles
    generator = torch.Generator(device="cpu").manual_seed(seed)
    shape = (count, cfg.channels, cfg.image_size, cfg.image_size)
    latents = torch.randn(shape, generator=generator, device="cpu").to(diffusion.device)
    batch_cond = cond.repeat(count, 1)
    block_size = math.ceil(cfg.timesteps / cfg.rrd_blocks)

    histories: list[list[tuple[torch.Tensor, float]]] = [[] for _ in range(count)]
    personal_best: list[torch.Tensor | None] = [None] * count
    personal_score = [float("-inf")] * count
    global_image: torch.Tensor | None = None
    global_latent: torch.Tensor | None = None
    global_score = float("-inf")

    for block in range(cfg.rrd_blocks):
        start = cfg.timesteps - 1 - block * block_size
        end = max(0, start - block_size + 1)
        latents, images = diffusion.denoise_segment(
            batch_cond, model, latents, start, end, return_x0=True
        )
        latents = latents.clone()
        scores = [
            score_image(cfg, images[index], objects)
            for index in range(count)
        ]

        for index, score in enumerate(scores):
            histories[index].append((latents[index].detach().clone(), score))
            if score > personal_score[index]:
                personal_score[index] = score
                personal_best[index] = latents[index].detach().clone()
            if score > global_score:
                global_score = score
                global_image = images[index].detach().clone()
                global_latent = latents[index].detach().clone()

        if block == cfg.rrd_blocks - 1:
            break

        jitter_generator = torch.Generator(device="cpu").manual_seed(
            seed + 100 + block
        )

        # Rewind particles that have fallen below their own earlier best.
        rewind_allowed = variant == "base" or block >= cfg.rrd_late_start
        if rewind_allowed:
            for index, score in enumerate(scores):
                snapshot = personal_best[index]
                if snapshot is None or score >= personal_score[index] - cfg.rrd_threshold:
                    continue
                if variant == "v3":
                    latents[index] = (
                        cfg.rrd_rewind_alpha * snapshot
                        + (1.0 - cfg.rrd_rewind_alpha) * latents[index]
                    )
                else:
                    latents[index] = snapshot.clone()
                latents[index] = latents[index] + cfg.rrd_jitter * torch.randn(
                    shape[1:], generator=jitter_generator, device="cpu"
                ).to(latents.device)

        # v2/v3 keep the best part of RTPD: resample strong particles.
        if variant in ("v2", "v3"):
            score_tensor = torch.tensor(
                scores, device=diffusion.device, dtype=torch.float32
            )
            weights = torch.softmax(score_tensor / max(cfg.rtpd_temperature, 1e-3), dim=0)
            indices = torch.multinomial(weights, count, replacement=True)
            latents = latents[indices]
            personal_best = [personal_best[int(i)] for i in indices]
            personal_score = [personal_score[int(i)] for i in indices]
            histories = [histories[int(i)] for i in indices]
            if global_latent is not None:
                latents[0] = global_latent.clone()

    if global_image is None:  # pragma: no cover
        raise RuntimeError("RRD produced no image")
    return global_image.unsqueeze(0), global_score


def rrd_anchor_search(cfg: Config, diffusion: Diffusion, model: torch.nn.Module,
                      cond: torch.Tensor, objects: list[Object], seed: int,
                      soft: bool = False) -> tuple[torch.Tensor, float]:
    """Evolution with trajectory rewind: the best part of RRD on the winner."""
    current = make_noise(cfg, diffusion, seed)
    image = diffusion.sample(cond, model=model, noise=current)
    best_score = score_image(cfg, image[0], objects)
    best_image = image
    best_noise = current.clone()

    for index in range(cfg.evolution_iterations):
        generator = torch.Generator(device="cpu").manual_seed(seed + 100 + index)
        candidate = current + cfg.evolution_sigma * torch.randn(
            current.shape, generator=generator, device="cpu"
        ).to(current.device)
        image = diffusion.sample(cond, model=model, noise=candidate)
        score = score_image(cfg, image[0], objects)
        if score > best_score:
            best_score, best_image, best_noise = score, image, candidate.clone()
        if score < best_score - cfg.rrd_threshold:
            jitter = cfg.rrd_jitter * torch.randn(
                current.shape, generator=generator, device="cpu"
            ).to(current.device)
            if soft:
                current = (
                    cfg.rrd_rewind_alpha * best_noise
                    + (1.0 - cfg.rrd_rewind_alpha) * candidate
                    + jitter
                )
            else:
                current = best_noise + jitter
        else:
            current = candidate
    return best_image, best_score
