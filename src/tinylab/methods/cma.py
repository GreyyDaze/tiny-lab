"""CMA-ES latent search with a learned critic.

Searches a low-dimensional latent subspace with a fixed random projection, so
the covariance matrix stays small even for image-sized noise.
"""

from __future__ import annotations

import math
from typing import Callable

import torch
import torch.nn as nn

from ..config import Config
from ..critic import TinyCritic
from ..models.toy_diffusion import Diffusion

ScoreFn = Callable[[torch.Tensor, torch.Tensor], float]


def critic_score_fn(critic: TinyCritic) -> ScoreFn:
    """Turn a critic into a score function for CMA-ES."""
    def score(image: torch.Tensor, cond: torch.Tensor) -> float:
        return _critic_score(critic, image, cond)
    return score


def _projection(cfg: Config, diffusion: Diffusion, seed: int) -> torch.Tensor:
    numel = cfg.channels * cfg.image_size * cfg.image_size
    generator = torch.Generator(device="cpu").manual_seed(seed + 555)
    matrix = torch.randn(
        numel, cfg.cma_dim, generator=generator, device="cpu"
    ) / math.sqrt(cfg.cma_dim)
    return matrix.to(diffusion.device)


def _critic_score(critic: TinyCritic, image: torch.Tensor,
                  cond: torch.Tensor) -> float:
    with torch.inference_mode():
        logit = critic(image, cond)
    return float(torch.sigmoid(logit)[0].item())


def cma_search(cfg: Config, diffusion: Diffusion, model: nn.Module,
               cond: torch.Tensor, seed: int, score_fn: ScoreFn) -> tuple[torch.Tensor, float]:
    """Run CMA-ES over projected noise; return best image and score."""
    dimension = cfg.cma_dim
    population = cfg.cma_population
    mu = population // 2
    weights = torch.tensor(
        [math.log(mu + 0.5) - math.log(index + 1) for index in range(mu)],
        dtype=torch.float32,
    )
    weights = weights / weights.sum()
    mu_eff = float(1.0 / (weights**2).sum().item())
    weights = weights.to(diffusion.device)

    c_sigma = (mu_eff + 2) / (dimension + mu_eff + 5)
    d_sigma = (
        1 + 2 * max(0.0, math.sqrt((mu_eff - 1) / (dimension + 1)) - 1) + c_sigma
    )
    c_c = (mu_eff + 2) / (dimension + mu_eff + 5)
    c1 = 2 / ((dimension + 1.3) ** 2 + mu_eff)
    c_mu = min(
        0.5,
        2 * (mu_eff - 2 + 1 / mu_eff) / ((dimension + 2) ** 2 + mu_eff),
    )
    chi_n = math.sqrt(dimension) * (1 - 1 / (4 * dimension) + 1 / (21 * dimension**2))

    mean = torch.zeros(dimension, device=diffusion.device)
    sigma = cfg.evolution_sigma
    covariance = torch.eye(dimension, device=diffusion.device)
    path_sigma = torch.zeros(dimension, device=diffusion.device)
    path_c = torch.zeros(dimension, device=diffusion.device)
    projection = _projection(cfg, diffusion, seed)
    shape = (1, cfg.channels, cfg.image_size, cfg.image_size)

    def evaluate(z: torch.Tensor) -> tuple[torch.Tensor, float]:
        noise = (projection @ z).view(shape)
        image = diffusion.sample(cond, model=model, noise=noise)
        return image, score_fn(image, cond)

    best_image, best_score = evaluate(mean)
    for generation in range(cfg.cma_generations):
        chol = torch.linalg.cholesky(covariance + torch.eye(
            dimension, device=diffusion.device
        ) * 1e-6)
        candidates: list[tuple[float, torch.Tensor, torch.Tensor]] = []
        for index in range(population):
            generator = torch.Generator(device="cpu").manual_seed(
                seed + 1000 + generation * population + index
            )
            noise_vector = torch.randn(dimension, generator=generator, device="cpu")
            z = mean + sigma * (chol @ noise_vector.to(diffusion.device))
            image, score = evaluate(z)
            candidates.append((score, z, image))
            if score > best_score:
                best_image, best_score = image, score

        candidates.sort(key=lambda item: item[0], reverse=True)
        selected = candidates[:mu]
        z_values = torch.stack([item[1] for item in selected])
        new_mean = (weights @ z_values).to(diffusion.device)
        step = (new_mean - mean) / sigma
        y_values = (z_values - mean) / sigma

        solved = torch.linalg.solve_triangular(
            chol, step.unsqueeze(1), upper=False
        ).squeeze(1)
        path_sigma = (1 - c_sigma) * path_sigma + math.sqrt(
            c_sigma * (2 - c_sigma) * mu_eff
        ) * solved
        sigma *= math.exp((c_sigma / d_sigma) * (
            float(path_sigma.norm()) / chi_n - 1
        ))

        h_sig = float(path_sigma.norm()) / math.sqrt(
            1 - (1 - c_sigma) ** (2 * (generation + 1))
        ) < (1.4 + 2 / (dimension + 1)) * chi_n
        path_c = (1 - c_c) * path_c + (
            math.sqrt(c_c * (2 - c_c) * mu_eff) * step if h_sig else torch.zeros_like(step)
        )
        rank_one = torch.outer(path_c, path_c) + (
            (1 - h_sig) * c_c * covariance if not h_sig else torch.zeros_like(covariance)
        )
        rank_mu = (y_values.T * weights.unsqueeze(0).to(diffusion.device)) @ y_values
        covariance = (
            (1 - c1 - c_mu) * covariance + c1 * rank_one + c_mu * rank_mu
        )
        mean = new_mean

    return best_image, best_score
