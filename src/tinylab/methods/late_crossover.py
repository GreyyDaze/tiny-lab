"""Late-stage elite crossover.

Run stable final-score evolution for most of the budget, then spend the last
fraction mixing the best latents found so far. Only final images are scored.
"""

from __future__ import annotations

import torch

from ..config import Config
from ..data import Object
from ..models.toy_diffusion import Diffusion
from ..verifiers import score_image
from .common import make_noise


def late_crossover_search(cfg: Config, diffusion: Diffusion,
                          model: torch.nn.Module, cond: torch.Tensor,
                          objects: list[Object], seed: int) -> tuple[torch.Tensor, float]:
    main_steps = int(cfg.evolution_iterations * (1.0 - cfg.crossover_final_fraction))
    final_steps = cfg.evolution_iterations - main_steps

    current = make_noise(cfg, diffusion, seed)
    image = diffusion.sample(cond, model=model, noise=current)
    current_score = score_image(cfg, image[0], objects)
    best_score, best_image, best_noise = current_score, image, current.clone()
    elites: list[tuple[float, torch.Tensor]] = [(current_score, current.clone())]

    def add_elite(score: float, noise: torch.Tensor) -> None:
        elites.append((score, noise.detach().clone()))
        elites.sort(key=lambda item: item[0], reverse=True)
        del elites[cfg.crossover_elites:]

    for index in range(main_steps):
        generator = torch.Generator(device="cpu").manual_seed(seed + 100 + index)
        candidate = current + cfg.evolution_sigma * torch.randn(
            current.shape, generator=generator, device="cpu"
        ).to(current.device)
        image = diffusion.sample(cond, model=model, noise=candidate)
        score = score_image(cfg, image[0], objects)
        if score > best_score:
            best_score, best_image, best_noise = score, image, candidate.clone()
        add_elite(score, candidate)
        if score >= current_score:
            current, current_score = candidate, score

    for index in range(final_steps):
        generator = torch.Generator(device="cpu").manual_seed(seed + 500 + index)
        elite_scores = torch.tensor(
            [item[0] for item in elites], dtype=torch.float32
        )
        weights = torch.softmax(elite_scores * 10.0, dim=0)
        chosen = torch.multinomial(weights, 2, replacement=False, generator=generator)
        first, second = elites[int(chosen[0])][1], elites[int(chosen[1])][1]
        alpha = float(torch.rand(1, generator=generator).item())
        child = alpha * first + (1.0 - alpha) * second
        child = child + cfg.crossover_sigma * torch.randn(
            child.shape, generator=generator, device="cpu"
        ).to(child.device)
        image = diffusion.sample(cond, model=model, noise=child)
        score = score_image(cfg, image[0], objects)
        if score > best_score:
            best_score, best_image, best_noise = score, image, child.clone()
        add_elite(score, child)

    return best_image, best_score
