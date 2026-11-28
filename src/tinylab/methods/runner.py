"""Generation methods for Phases A and B.

Every method returns (image, score). The score comes from the toy oracle
verifier, never from ground truth hidden inside the model.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn

from ..config import Config
from ..data import encode_program, encode_prompt, parse_prompt, verify
from ..models import HyperUNet, ProgramUNet
from ..models.toy_diffusion import Diffusion

PHASE_A_METHODS = ("baseline", "best-of-n", "ensemble", "evolution")
PHASE_B_METHODS = ("program", "hyper")
METHODS = PHASE_A_METHODS + PHASE_B_METHODS


def _condition(cfg: Config, prompt: str, device: torch.device,
               method: str) -> tuple[torch.Tensor, list]:
    objects = parse_prompt(prompt)
    encoder = encode_program if method == "program" else encode_prompt
    cond = torch.from_numpy(encoder(objects)).unsqueeze(0).to(device)
    return cond, objects


def _noise(cfg: Config, diffusion: Diffusion, seed: int) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    shape = (1, cfg.channels, cfg.image_size, cfg.image_size)
    return torch.randn(shape, generator=generator, device="cpu").to(diffusion.device)


def _score(cfg: Config, image: torch.Tensor, objects: list) -> float:
    return verify(image[0], objects, cfg.image_size)


def generate(cfg: Config, method: str, models: Sequence[nn.Module],
             diffusion: Diffusion, prompt: str, seed: int) -> tuple[torch.Tensor, float]:
    """Generate one image with the selected method."""
    if method not in METHODS:
        raise ValueError(f"Unknown method: {method}")
    if method == "ensemble" and len(models) < 2:
        raise ValueError("ensemble requires two models")
    if method == "program" and not isinstance(models[0], ProgramUNet):
        raise ValueError("program requires a ProgramUNet checkpoint")
    if method == "hyper" and not isinstance(models[0], HyperUNet):
        raise ValueError("hyper requires a HyperUNet checkpoint")

    cond, objects = _condition(cfg, prompt, diffusion.device, method)
    torch.manual_seed(seed)
    noise = _noise(cfg, diffusion, seed)

    if method in ("baseline", "program", "hyper"):
        image = diffusion.sample(cond, model=models[0], noise=noise)
        return image, _score(cfg, image, objects)

    if method == "best-of-n":
        best_image: torch.Tensor | None = None
        best_score = -1.0
        for index in range(cfg.candidates):
            candidate_noise = _noise(cfg, diffusion, seed + index)
            image = diffusion.sample(cond, model=models[0], noise=candidate_noise)
            score = _score(cfg, image, objects)
            if score > best_score:
                best_image, best_score = image, score
        assert best_image is not None
        return best_image, best_score

    if method == "ensemble":
        first, second = models[0], models[1]
        gate = cfg.gate

        def mixed(x: torch.Tensor, t: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
            return (1.0 - gate) * first(x, t, c) + gate * second(x, t, c)

        image = diffusion.sample(cond, eps_fn=mixed, noise=noise)
        return image, _score(cfg, image, objects)

    # evolution: (1+1) strategy over the initial noise, no gradients.
    best_noise = noise
    best_image = diffusion.sample(cond, model=models[0], noise=best_noise)
    best_score = _score(cfg, best_image, objects)
    for index in range(cfg.evolution_iterations):
        torch.manual_seed(seed + 100 + index)
        candidate_noise = best_noise + cfg.evolution_sigma * torch.randn_like(best_noise)
        image = diffusion.sample(cond, model=models[0], noise=candidate_noise)
        score = _score(cfg, image, objects)
        if score > best_score:
            best_noise, best_image, best_score = candidate_noise, image, score
    return best_image, best_score
