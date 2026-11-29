"""Multi-critic ensemble: blend learned critic and oracle during search."""

from __future__ import annotations

import torch

from ..config import Config
from ..critic import TinyCritic
from ..data import Object
from ..models.toy_diffusion import Diffusion
from ..verifiers import score_image
from .cma import cma_search
from .cma import ScoreFn


def ensemble_score_fn(cfg: Config, critic: TinyCritic,
                      objects: list[Object]) -> ScoreFn:
    weight = cfg.ensemble_critic_weight

    def score(image: torch.Tensor, cond: torch.Tensor) -> float:
        oracle = score_image(cfg, image[0], objects)
        with torch.inference_mode():
            learned = float(torch.sigmoid(critic(image, cond)[0]).item())
        return (1.0 - weight) * oracle + weight * learned

    return score


def ensemble_critic_search(cfg: Config, diffusion: Diffusion,
                           model: torch.nn.Module, critic: TinyCritic,
                           cond: torch.Tensor, objects: list[Object],
                           seed: int) -> tuple[torch.Tensor, float]:
    return cma_search(
        cfg, diffusion, model, cond, seed,
        ensemble_score_fn(cfg, critic, objects),
    )
