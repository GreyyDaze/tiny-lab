"""Generation methods for Phases A and B.

Every method returns (image, score). The score comes from the toy oracle
verifier, never from ground truth hidden inside the model.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn

from ..config import Config
from ..critic import TinyCritic
from ..data import encode_program, encode_prompt, parse_prompt
from ..verifiers import score_image
from ..models import HyperUNet, ProgramUNet
from ..models.toy_diffusion import Diffusion
from .cma import critic_score_fn, cma_search
from .common import make_noise as _noise
from .dps import dps_search
from .ensemble_critic import ensemble_critic_search
from .genetic import genetic_search
from .gradient import gradient_refine
from .guidance import guidance_search
from .feedback import feedback_evolution
from .hill_climb import hill_climb
from .island_crossover import island_crossover_search
from .late_crossover import late_crossover_search
from .memory import memory_search
from .rtpd import rtpd_search
from .rrd import rrd_anchor_search, rrd_search

PHASE_A_METHODS = ("baseline", "best-of-n", "ensemble", "evolution")
PHASE_B_METHODS = ("program", "hyper")
PHASE_C_METHODS = ("cma-evolution", "cma-search", "gradient", "annealed-evolution")
PHASE_D_METHODS = ("genetic", "guidance", "memory", "dps", "ensemble-cma")
PHASE_E_METHODS = ("rtpd",)
PHASE_F_METHODS = (
    "rrd", "rrd-v2", "rrd-v3", "rrd-anchor", "rrd-anchor-soft"
)
PHASE_G_METHODS = ("late-crossover", "island-crossover")
PHASE_H_METHODS = ("feedback-evolution",)
METHODS = (
    PHASE_A_METHODS + PHASE_B_METHODS + PHASE_C_METHODS
    + PHASE_D_METHODS + PHASE_E_METHODS + PHASE_F_METHODS
    + PHASE_G_METHODS + PHASE_H_METHODS
)


def _condition(cfg: Config, prompt: str, device: torch.device,
               method: str) -> tuple[torch.Tensor, list]:
    objects = parse_prompt(prompt)
    encoder = encode_program if method == "program" else encode_prompt
    cond = torch.from_numpy(encoder(objects)).unsqueeze(0).to(device)
    return cond, objects


def _score(cfg: Config, image: torch.Tensor, objects: list) -> float:
    return score_image(cfg, image[0], objects)


def generate(cfg: Config, method: str, models: Sequence[nn.Module],
             diffusion: Diffusion, prompt: str, seed: int,
             critic: TinyCritic | None = None) -> tuple[torch.Tensor, float]:
    """Generate one image with the selected method."""
    if method not in METHODS:
        raise ValueError(f"Unknown method: {method}")
    if method == "ensemble" and len(models) < 2:
        raise ValueError("ensemble requires two models")
    if method in ("cma-evolution", "dps", "ensemble-cma") and critic is None:
        raise ValueError(f"{method} requires a trained critic")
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

    if method == "gradient":
        image, score = gradient_refine(
            cfg, diffusion, models[0], cond, objects, seed
        )
        return image, score

    if method == "feedback-evolution":
        image, score = feedback_evolution(
            cfg, diffusion, models[0], cond, objects, seed
        )
        return image, score

    if method == "late-crossover":
        image, score = late_crossover_search(
            cfg, diffusion, models[0], cond, objects, seed
        )
        return image, score

    if method == "island-crossover":
        image, score = island_crossover_search(
            cfg, diffusion, models[0], cond, objects, seed
        )
        return image, score

    if method == "rtpd":
        image, score = rtpd_search(cfg, diffusion, models[0], cond, objects, seed)
        return image, score

    if method in ("rrd", "rrd-v2", "rrd-v3"):
        variant = method.replace("rrd", "base") if method == "rrd" else method.split("-", 1)[1]
        image, score = rrd_search(
            cfg, diffusion, models[0], cond, objects, seed, variant=variant
        )
        return image, score

    if method in ("rrd-anchor", "rrd-anchor-soft"):
        image, score = rrd_anchor_search(
            cfg, diffusion, models[0], cond, objects, seed,
            soft=method.endswith("soft"),
        )
        return image, score

    if method == "genetic":
        image, score = genetic_search(cfg, diffusion, models[0], cond, objects, seed)
        return image, score

    if method == "guidance":
        image, score = guidance_search(cfg, diffusion, models[0], cond, objects, seed)
        return image, score

    if method == "memory":
        image, score = memory_search(cfg, diffusion, models[0], cond, objects, seed)
        return image, score

    if method == "dps":
        image, score = dps_search(
            cfg, diffusion, models[0], critic, cond, objects, seed  # type: ignore[arg-type]
        )
        return image, score

    if method == "ensemble-cma":
        image, score = ensemble_critic_search(
            cfg, diffusion, models[0], critic, cond, objects, seed  # type: ignore[arg-type]
        )
        return image, score

    if method in ("cma-evolution", "cma-search"):
        if method == "cma-evolution":
            score_fn = critic_score_fn(critic)  # type: ignore[arg-type]
        else:
            def score_fn(image: torch.Tensor, condition: torch.Tensor) -> float:
                return _score(cfg, image, objects)

        image, search_score = cma_search(
            cfg, diffusion, models[0], cond, seed, score_fn
        )
        # Report the same oracle score used by every other method so results
        # are comparable, even when the critic drives the search.
        return image, _score(cfg, image, objects)

    if method == "annealed-evolution":
        best_noise = noise
        best_image = diffusion.sample(cond, model=models[0], noise=best_noise)
        best_score = _score(cfg, best_image, objects)
        total = max(1, cfg.evolution_iterations - 1)
        for index in range(cfg.evolution_iterations):
            fraction = index / total
            sigma = cfg.evolution_sigma * (
                1.0 - (1.0 - cfg.anneal_final) * fraction
            )
            torch.manual_seed(seed + 100 + index)
            candidate_noise = best_noise + sigma * torch.randn_like(best_noise)
            image = diffusion.sample(cond, model=models[0], noise=candidate_noise)
            score = _score(cfg, image, objects)
            if score > best_score:
                best_noise, best_image, best_score = candidate_noise, image, score
        return best_image, best_score

    # evolution: (1+1) strategy over the initial noise, no gradients.
    result = hill_climb(cfg, diffusion, models[0], cond, objects, seed)
    return result["image"], result["score"]  # type: ignore[return-value]
