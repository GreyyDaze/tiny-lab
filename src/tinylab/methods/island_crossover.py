"""Island model: independent evolution chains, novelty-filtered crossover.

Extra chains and crossover children are additive samples. The best-so-far is
always kept, so they cannot reduce the final score.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ..config import Config
from ..data import Object
from ..models.toy_diffusion import Diffusion
from ..verifiers import score_image
from .hill_climb import hill_climb


def _cosine(first: torch.Tensor, second: torch.Tensor) -> float:
    return float(F.cosine_similarity(first.flatten(), second.flatten(), dim=0))


def island_crossover_search(cfg: Config, diffusion: Diffusion,
                            model: torch.nn.Module, cond: torch.Tensor,
                            objects: list[Object], seed: int) -> tuple[torch.Tensor, float]:
    main = hill_climb(
        cfg, diffusion, model, cond, objects, seed, keep_elites=cfg.island_elites
    )
    best_image, best_score = main["image"], main["score"]
    pool: list[tuple[float, torch.Tensor, int]] = [
        (score, noise, 0) for score, noise in main["elites"]
    ]

    for island in range(1, cfg.island_count):
        result = hill_climb(
            cfg, diffusion, model, cond, objects,
            seed + island * 10_000, keep_elites=cfg.island_elites,
        )
        if result["score"] > best_score:
            best_score, best_image = result["score"], result["image"]
        pool.extend(
            (score, noise, island) for score, noise in result["elites"]
        )

    selected: list[tuple[float, torch.Tensor, int]] = []
    for candidate in sorted(pool, key=lambda item: item[0], reverse=True):
        if all(
            _cosine(candidate[1], kept[1]) < cfg.island_novelty
            for kept in selected
        ):
            selected.append(candidate)

    islands = sorted({item[2] for item in selected})
    if len(islands) >= 2:
        for index in range(cfg.island_children):
            generator = torch.Generator(device="cpu").manual_seed(seed + 2000 + index)
            chosen_islands = torch.tensor(islands)
            pair = torch.multinomial(
                torch.ones(len(islands)), 2, replacement=False, generator=generator
            )
            first_island, second_island = int(pair[0]), int(pair[1])
            first_group = [item for item in selected if item[2] == chosen_islands[first_island]]
            second_group = [item for item in selected if item[2] == chosen_islands[second_island]]
            first = first_group[int(torch.randint(len(first_group), (1,), generator=generator))]
            second = second_group[int(torch.randint(len(second_group), (1,), generator=generator))]
            alpha = float(torch.rand(1, generator=generator).item())
            child = alpha * first[1] + (1.0 - alpha) * second[1]
            child = child + cfg.island_sigma * torch.randn(
                child.shape, generator=generator, device="cpu"
            ).to(child.device)
            image = diffusion.sample(cond, model=model, noise=child)
            score = score_image(cfg, image[0], objects)
            if score > best_score:
                best_score, best_image = score, image

    return best_image, best_score
