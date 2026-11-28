"""Phase B: a small hypernetwork generates prompt-specific FiLM weights."""

from __future__ import annotations

import torch
import torch.nn as nn

from ..config import Config
from .toy_diffusion import ToyUNet


class HyperUNet(ToyUNet):
    """Base FiLM weights plus a low-rank, prompt-generated weight delta."""

    def __init__(self, cfg: Config, rank: int = 4, scale: float = 0.1) -> None:
        super().__init__(cfg)
        self.rank = rank
        self.scale = scale
        self.hyper_a = nn.Linear(cfg.cond_dim, rank * cfg.cond_dim)
        self.hyper_b = nn.Linear(cfg.cond_dim, rank * self.film_dim)

    def _project_condition(self, cond: torch.Tensor) -> torch.Tensor:
        base = self.cond_proj(cond)
        a = self.hyper_a(cond).view(-1, self.rank, self.cond_dim)
        b = self.hyper_b(cond).view(-1, self.film_dim, self.rank)
        direction = torch.bmm(a, cond.unsqueeze(-1)).squeeze(-1)
        delta = torch.bmm(b, direction.unsqueeze(-1)).squeeze(-1)
        return base + self.scale * delta
