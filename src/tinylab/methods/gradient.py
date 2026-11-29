"""Differentiable reward-guided latent refinement.

Uses the toy verifier as a differentiable reward and backpropagates through
the entire sampling chain into the initial noise. At real scale the same
mechanism can use a CLIP/VLM critic instead.
"""

from __future__ import annotations

import torch

from ..config import Config
from ..data import COLOR_VEC, POS_FRACTION, Object
from ..models.toy_diffusion import Diffusion
from ..verifiers import score_image
from .common import make_noise


def differentiable_score(image: torch.Tensor, objects: list[Object],
                         size: int) -> torch.Tensor:
    """Differentiable equivalent of data.verify for a small prompt."""
    coordinates = torch.arange(size, device=image.device)
    ys, xs = torch.meshgrid(coordinates, coordinates, indexing="ij")
    radius = max(2, size // 6)
    scores: list[torch.Tensor] = []
    for color, shape, position in objects:
        center = POS_FRACTION[position] * (size - 1)
        if shape == "square":
            mask = ((xs - center).abs() <= radius) & ((ys - center).abs() <= radius)
        else:
            mask = (xs - center) ** 2 + (ys - center) ** 2 <= radius**2
        target = torch.as_tensor(
            COLOR_VEC[color], dtype=image.dtype, device=image.device
        ).view(-1, 1)
        pixels = image[0][:, mask]
        distance = (pixels - target).abs().mean()
        scores.append((1.0 - distance / 2.0).clamp(0.0, 1.0))
    return torch.stack(scores).mean()


def gradient_refine(cfg: Config, diffusion: Diffusion, model: torch.nn.Module,
                    cond: torch.Tensor, objects: list[Object],
                    seed: int) -> tuple[torch.Tensor, float]:
    """Ascend the differentiable score with respect to the initial noise."""
    noise = make_noise(cfg, diffusion, seed).detach().requires_grad_(True)
    best_image: torch.Tensor | None = None
    best_score = float("-inf")
    for step in range(cfg.gradient_steps + 1):
        torch.manual_seed(seed + step)
        image = diffusion.sample(cond, model=model, noise=noise, grad=True)
        score = differentiable_score(image, objects, cfg.image_size)
        oracle = score_image(cfg, image.detach()[0], objects)
        if oracle > best_score:
            best_score, best_image = oracle, image.detach().clone()
        if step == cfg.gradient_steps:
            break
        model.zero_grad(set_to_none=True)
        score.backward()
        if noise.grad is None:
            break
        with torch.no_grad():
            noise = (noise + cfg.gradient_lr * noise.grad).detach().requires_grad_(True)
    if best_image is None:  # pragma: no cover - loop always runs once
        raise RuntimeError("Gradient refinement produced no image")
    return best_image, best_score
