"""Train the toy diffusion model. Saved checkpoints are config + state_dict."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .config import Config, resolve_device, run_path
from .data import ShapeDataset
from .logging_utils import atomic_write_json
from .models.toy_diffusion import Diffusion, ToyUNet


def _checkpoint_path(cfg: Config, name: str) -> Path:
    return run_path(cfg, name) / "model.pt"


def save_checkpoint(cfg: Config, name: str, model: ToyUNet) -> Path:
    path = _checkpoint_path(cfg, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"config": cfg.to_dict(), "state_dict": model.state_dict()}
    torch.save(payload, path)
    return path


def load_checkpoint(cfg: Config, name: str,
                    device: torch.device) -> tuple[ToyUNet, Diffusion]:
    path = _checkpoint_path(cfg, name)
    if not path.exists():
        raise FileNotFoundError(f"No checkpoint at {path}; train it first")
    payload = torch.load(path, map_location=device, weights_only=False)
    model = ToyUNet(cfg).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, Diffusion(cfg, device)


def train(cfg: Config, name: str) -> dict[str, object]:
    """Train a toy model and return a structured record."""
    device = torch.device(resolve_device(cfg.device))
    model, diffusion = ToyUNet(cfg).to(device), Diffusion(cfg, device)
    dataset = ShapeDataset(
        size=max(256, cfg.batch_size * 8),
        count=cfg.train_steps + 1,
        seed=cfg.seed,
        image_size=cfg.image_size,
    )
    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(cfg.seed),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    batches = iter(loader)
    losses: list[float] = []
    model.train()
    for step in range(cfg.train_steps):
        try:
            x0, cond = next(batches)
        except StopIteration:
            batches = iter(loader)
            x0, cond = next(batches)
        x0 = x0.to(device)
        cond = cond.to(device)
        t = torch.randint(0, cfg.timesteps, (x0.shape[0],), device=device)
        noise = torch.randn_like(x0)
        noisy = diffusion.q_sample(x0, t, noise)
        prediction = model(noisy, t, cond)
        loss = F.mse_loss(prediction, noise)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
        if step % 50 == 0 or step == cfg.train_steps - 1:
            print(f"step {step + 1}/{cfg.train_steps} loss {losses[-1]:.4f}")
    checkpoint = save_checkpoint(cfg, name, model)
    record = {
        "kind": "train",
        "name": name,
        "config": cfg.to_dict(),
        "device": str(device),
        "final_loss": losses[-1],
        "mean_loss_last_20": float(sum(losses[-20:]) / len(losses[-20:])),
        "checkpoint": str(checkpoint),
    }
    atomic_write_json(run_path(cfg, name) / "train.json", record)
    return record
