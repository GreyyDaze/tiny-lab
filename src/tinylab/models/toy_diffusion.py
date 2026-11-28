"""Tiny conditional diffusion model and DDPM sampler.

Deliberately small: it runs in seconds on M1 and exists to validate methods,
not to generate useful images.
"""

from __future__ import annotations

from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import Config

EpsFn = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


def sinusoidal_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    exponents = torch.arange(half, device=t.device, dtype=torch.float32) / half
    angles = t.float().unsqueeze(1) * (10000.0**-exponents).unsqueeze(0)
    embedding = torch.cat((torch.sin(angles), torch.cos(angles)), dim=1)
    if dim % 2:
        embedding = torch.cat(
            (embedding, torch.zeros_like(embedding[:, :1])), dim=1
        )
    return embedding


class ToyUNet(nn.Module):
    """A one-level UNet conditioned on a compact prompt vector via FiLM."""

    def __init__(self, cfg: Config) -> None:
        super().__init__()
        channels = cfg.base_channels
        self.film_dim = channels * 2
        self.cond_dim = cfg.cond_dim
        self.time_embed = nn.Linear(cfg.time_dim, cfg.time_dim)
        self.time_proj = nn.Linear(cfg.time_dim, 1)
        self.cond_proj = nn.Linear(cfg.cond_dim, self.film_dim)
        self.in_conv = nn.Conv2d(cfg.channels + 1, channels, 3, padding=1)
        self.down = nn.Conv2d(channels, channels * 2, 3, stride=2, padding=1)
        self.mid = nn.Conv2d(channels * 2, channels * 2, 3, padding=1)
        self.up = nn.ConvTranspose2d(channels * 2, channels, 2, stride=2)
        self.out = nn.Conv2d(channels * 2, cfg.channels, 3, padding=1)

    def _project_condition(self, cond: torch.Tensor) -> torch.Tensor:
        """Map a condition to FiLM parameters. Subclasses override this."""
        return self.cond_proj(cond)

    def forward(self, x: torch.Tensor, t: torch.Tensor,
                cond: torch.Tensor) -> torch.Tensor:
        time = F.silu(self.time_embed(sinusoidal_embedding(t, self.time_embed.in_features)))
        time_map = self.time_proj(time).view(-1, 1, 1, 1).expand(-1, -1, *x.shape[-2:])
        skip = F.silu(self.in_conv(torch.cat((x, time_map), dim=1)))
        hidden = F.silu(self.down(skip))
        hidden = F.silu(self.mid(hidden))
        film = self._project_condition(cond).view(-1, self.film_dim, 1, 1)
        hidden = hidden * (1.0 + film)
        hidden = F.silu(self.up(hidden))
        return self.out(torch.cat((hidden, skip), dim=1))


class Diffusion:
    """Linear-beta DDPM with an overridable epsilon function for method tests."""

    def __init__(self, cfg: Config, device: torch.device) -> None:
        self.device = device
        self.timesteps = cfg.timesteps
        self.channels = cfg.channels
        self.image_size = cfg.image_size
        betas = torch.linspace(1e-4, 0.02, cfg.timesteps, device=device)
        alphas = 1.0 - betas
        alpha_bar = torch.cumprod(alphas, dim=0)
        self.betas = betas
        self.sqrt_alpha = torch.sqrt(alphas)
        self.sqrt_alpha_bar = torch.sqrt(alpha_bar)
        self.sqrt_one_minus_alpha_bar = torch.sqrt(1.0 - alpha_bar)

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor,
                 noise: torch.Tensor) -> torch.Tensor:
        shape = (-1, 1, 1, 1)
        return (
            self.sqrt_alpha_bar[t].view(shape) * x0
            + self.sqrt_one_minus_alpha_bar[t].view(shape) * noise
        )

    def sample(self, cond: torch.Tensor, model: nn.Module | None = None,
               eps_fn: EpsFn | None = None,
               noise: torch.Tensor | None = None,
               grad: bool = False,
               guidance_scale: float = 1.0,
               step_guide: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
               guide_lr: float = 0.0) -> torch.Tensor:
        if model is None and eps_fn is None:
            raise ValueError("Provide either model or eps_fn")
        needs_grad = grad or step_guide is not None
        context = torch.enable_grad() if needs_grad else torch.inference_mode()
        with context:
            return self._sample_impl(
                cond, model, eps_fn, noise, guidance_scale, step_guide, guide_lr
            )

    def _sample_impl(self, cond: torch.Tensor, model: nn.Module | None,
                     eps_fn: EpsFn | None, noise: torch.Tensor | None,
                     guidance_scale: float,
                     step_guide: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor] | None,
                     guide_lr: float) -> torch.Tensor:
        batch = cond.shape[0]
        shape = (batch, self.channels, self.image_size, self.image_size)
        x = (
            torch.randn(shape, device=self.device)
            if noise is None
            else noise.to(self.device)
        )
        for step in reversed(range(self.timesteps)):
            t = torch.full((batch,), step, device=self.device, dtype=torch.long)
            current = x
            epsilon = (
                eps_fn(current, t, cond)
                if eps_fn is not None
                else model(current, t, cond)  # type: ignore[union-attr]
            )
            if guidance_scale != 1.0 and model is not None and eps_fn is None:
                uncond = model(current, t, torch.zeros_like(cond))
                epsilon = uncond + guidance_scale * (epsilon - uncond)
            beta = self.betas[step].view(-1, 1, 1, 1)
            sqrt_one = self.sqrt_one_minus_alpha_bar[step].view(-1, 1, 1, 1)
            sqrt_alpha = self.sqrt_alpha[step].view(-1, 1, 1, 1)
            sqrt_ab = self.sqrt_alpha_bar[step].view(-1, 1, 1, 1)
            predicted_x0 = (current - sqrt_one * epsilon) / sqrt_ab
            updated = (current - beta / sqrt_one * epsilon) / sqrt_alpha
            if step > 0:
                updated = updated + torch.sqrt(beta) * torch.randn_like(updated)
            if step_guide is not None:
                loss = step_guide(predicted_x0.clamp(-1.0, 1.0), t, cond)
                gradient = torch.autograd.grad(loss, current, allow_unused=True)[0]
                if gradient is not None:
                    updated = updated + guide_lr * gradient
            x = updated
        return torch.clamp(x, -1.0, 1.0)

    @torch.inference_mode()
    def denoise_segment(self, cond: torch.Tensor, model: nn.Module,
                        latents: torch.Tensor, start_step: int,
                        end_step: int, guidance_scale: float = 1.0,
                        return_x0: bool = False) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Denoise a batch from start_step down to end_step (inclusive)."""
        if not 0 <= end_step <= start_step < self.timesteps:
            raise ValueError("Invalid denoising segment")
        x = latents
        batch = cond.shape[0]
        for step in range(start_step, end_step - 1, -1):
            t = torch.full((batch,), step, device=self.device, dtype=torch.long)
            epsilon = model(x, t, cond)
            if guidance_scale != 1.0:
                uncond = model(x, t, torch.zeros_like(cond))
                epsilon = uncond + guidance_scale * (epsilon - uncond)
            beta = self.betas[step].view(-1, 1, 1, 1)
            sqrt_one = self.sqrt_one_minus_alpha_bar[step].view(-1, 1, 1, 1)
            sqrt_alpha = self.sqrt_alpha[step].view(-1, 1, 1, 1)
            sqrt_ab = self.sqrt_alpha_bar[step].view(-1, 1, 1, 1)
            predicted_x0 = (x - sqrt_one * epsilon) / sqrt_ab
            x = (x - beta / sqrt_one * epsilon) / sqrt_alpha
            if step > 0:
                x = x + torch.sqrt(beta) * torch.randn_like(x)
        if return_x0:
            return x, predicted_x0.clamp(-1.0, 1.0)
        return x


def build_components(cfg: Config, device: torch.device) -> tuple[ToyUNet, Diffusion]:
    """Create a fresh model and matching diffusion process."""
    return ToyUNet(cfg).to(device), Diffusion(cfg, device)
