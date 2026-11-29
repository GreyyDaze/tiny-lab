"""Small learned critic for toy image-prompt matching.

Replaces the oracle verifier for the CMA-ES experiment. Trained only on
synthetic pairs; no downloads.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import Config, resolve_device, run_path
from .data import encode_prompt, objects_for, parse_prompt, render
from .logging_utils import atomic_write_json


class TinyCritic(nn.Module):
    """Scores how well an image matches a condition vector."""

    def __init__(self, cfg: Config) -> None:
        super().__init__()
        channels = cfg.base_channels
        self.encoder = nn.Sequential(
            nn.Conv2d(cfg.channels, channels, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(channels, channels * 2, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.cond = nn.Sequential(
            nn.Linear(cfg.cond_dim, channels * 2), nn.SiLU()
        )
        self.head = nn.Sequential(
            nn.Linear(channels * 4, channels * 2),
            nn.SiLU(),
            nn.Linear(channels * 2, 1),
        )

    def forward(self, image: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        features = self.encoder(image)
        return self.head(torch.cat((features, self.cond(cond)), dim=1)).squeeze(-1)


def _checkpoint_path(cfg: Config, name: str) -> Path:
    return run_path(cfg, name) / "critic.pt"


def save_critic(cfg: Config, name: str, critic: TinyCritic) -> Path:
    path = _checkpoint_path(cfg, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"config": cfg.to_dict(), "state_dict": critic.state_dict()}, path
    )
    return path


def load_critic(cfg: Config, name: str, device: torch.device) -> TinyCritic:
    path = _checkpoint_path(cfg, name)
    if not path.exists():
        raise FileNotFoundError(f"No critic at {path}; train it first")
    payload = torch.load(path, map_location=device, weights_only=False)
    critic = TinyCritic(cfg).to(device)
    critic.load_state_dict(payload["state_dict"])
    critic.eval()
    return critic


def train_critic(cfg: Config, name: str) -> dict[str, object]:
    """Train on matched and mismatched (image, prompt) pairs."""
    device = torch.device(resolve_device(cfg.device))
    model = TinyCritic(cfg).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    losses: list[float] = []
    model.train()
    for step in range(cfg.critic_steps):
        positive_index = (step * 7) % 4096
        positive = objects_for(positive_index, cfg.seed)
        positive_cond = encode_prompt(positive)
        negative_index = positive_index + 1
        negative = objects_for(negative_index, cfg.seed + 997)
        while np.array_equal(encode_prompt(negative), positive_cond):
            negative_index += 1
            negative = objects_for(negative_index, cfg.seed + 997)
        positive_image = torch.from_numpy(render(positive, cfg.image_size)).to(device)
        cond_positive = torch.from_numpy(positive_cond).to(device)
        cond_negative = torch.from_numpy(encode_prompt(negative)).to(device)
        images = torch.stack([positive_image, positive_image])
        conds = torch.stack([cond_positive, cond_negative])
        labels = torch.tensor([1.0, 0.0], device=device)
        logits = model(images, conds)
        loss = F.binary_cross_entropy_with_logits(logits, labels)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
        if step % 100 == 0 or step == cfg.critic_steps - 1:
            print(f"critic step {step + 1}/{cfg.critic_steps} loss {losses[-1]:.4f}")
    checkpoint = save_critic(cfg, name, model)
    record = {
        "kind": "train-critic",
        "name": name,
        "config": cfg.to_dict(),
        "final_loss": losses[-1],
        "checkpoint": str(checkpoint),
    }
    atomic_write_json(run_path(cfg, name) / "critic.json", record)
    return record


def train_rugged_critic(cfg: Config, name: str, steps: int,
                        samples: int) -> dict[str, object]:
    """Train a CNN critic on labels from the rugged verifier itself."""
    from .data import held_out_prompts
    from .methods.common import make_noise
    from .training import load_checkpoint
    from .verifiers import rugged_verify

    device = torch.device(resolve_device(cfg.device))
    critic = TinyCritic(cfg).to(device)
    generator_model, diffusion, _ = load_checkpoint(
        cfg, "base800", device
    )
    generator_model.eval()
    optimizer = torch.optim.AdamW(
        critic.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    prompts = held_out_prompts(samples, cfg.seed + 1234)
    losses: list[float] = []
    critic.train()
    for step in range(steps):
        index = (step * 7) % samples
        objects = parse_prompt(prompts[index])
        cond = torch.from_numpy(encode_prompt(objects)).unsqueeze(0).to(device)
        noise = make_noise(cfg, diffusion, cfg.seed + 9000 + index)
        with torch.inference_mode():
            image = diffusion.sample(cond, model=generator_model, noise=noise)
        image = image.clone()
        label = rugged_verify(
            image.detach()[0], objects, cfg.image_size, cfg.rugged_variant
        )
        logit = critic(image, cond)
        target = torch.tensor([label], dtype=logit.dtype, device=device)
        loss = F.mse_loss(logit, target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
        if step % 100 == 0 or step == steps - 1:
            print(f"rugged critic step {step + 1}/{steps} loss {losses[-1]:.4f}")
    checkpoint = save_critic(cfg, name, critic)
    record = {
        "kind": "train-rugged-critic",
        "name": name,
        "steps": steps,
        "samples": samples,
        "config": cfg.to_dict(),
        "final_loss": losses[-1],
        "checkpoint": str(checkpoint),
    }
    atomic_write_json(run_path(cfg, name) / "critic.json", record)
    return record
