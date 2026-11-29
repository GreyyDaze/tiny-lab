"""Latent crossover: genetic search over initial noise."""

from __future__ import annotations

import torch

from ..config import Config
from ..data import Object
from ..models.toy_diffusion import Diffusion
from ..verifiers import score_image
from .common import make_noise


def genetic_search(cfg: Config, diffusion: Diffusion, model: torch.nn.Module,
                   cond: torch.Tensor, objects: list[Object],
                   seed: int) -> tuple[torch.Tensor, float]:
    """Keep top-k latents, crossover and mutate children."""
    population: list[tuple[float, torch.Tensor, torch.Tensor]] = []
    for index in range(cfg.genetic_population):
        noise = make_noise(cfg, diffusion, seed + index)
        image = diffusion.sample(cond, model=model, noise=noise)
        score = score_image(cfg, image[0], objects)
        population.append((score, noise, image))
    population.sort(key=lambda item: item[0], reverse=True)
    best_score, best_noise, best_image = population[0]

    for generation in range(cfg.genetic_generations):
        elites = population[:2]
        children: list[tuple[float, torch.Tensor, torch.Tensor]] = []
        for index in range(cfg.genetic_population - 2):
            generator = torch.Generator(device="cpu").manual_seed(
                seed + 1000 + generation * 100 + index
            )
            alpha = float(torch.rand(1, generator=generator).item())
            parent_a, parent_b = elites[0][1], elites[1][1]
            noise = (
                alpha * parent_a
                + (1.0 - alpha) * parent_b
                + cfg.genetic_sigma
                * torch.randn(
                    parent_a.shape, generator=generator, device="cpu"
                ).to(parent_a.device)
            )
            image = diffusion.sample(cond, model=model, noise=noise)
            score = score_image(cfg, image[0], objects)
            children.append((score, noise, image))
            if score > best_score:
                best_score, best_noise, best_image = score, noise, image
        population = elites + children
        population.sort(key=lambda item: item[0], reverse=True)

    return best_image, best_score
