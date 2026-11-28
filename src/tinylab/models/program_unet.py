"""Phase B: conditioning on a discrete object program instead of a bag of bits."""

from __future__ import annotations

import torch
import torch.nn as nn

from ..config import Config
from ..data import VOCAB_SIZE
from .toy_diffusion import ToyUNet


class ProgramEncoder(nn.Module):
    """Embed a padded token program into one FiLM vector."""

    def __init__(self, dim: int, out_dim: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(VOCAB_SIZE, dim, padding_idx=0)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, out_dim)
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(tokens.long())
        mask = (tokens != 0).unsqueeze(-1)
        pooled = (embedded * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        return self.mlp(pooled)


class ProgramUNet(ToyUNet):
    """ToyUNet whose condition is a structured token program."""

    def __init__(self, cfg: Config) -> None:
        super().__init__(cfg)
        self.program_encoder = ProgramEncoder(cfg.cond_emb_dim, self.film_dim)

    def _project_condition(self, cond: torch.Tensor) -> torch.Tensor:
        return self.program_encoder(cond)
