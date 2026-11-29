"""Evaluate a method on held-out prompts and write a JSON result."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import torch

from ..config import Config, resolve_device
from ..critic import load_critic
from ..data import held_out_prompts
from ..logging_utils import write_result
from ..methods import METHODS, generate
from ..training import load_checkpoint


def evaluate(cfg: Config, name: str, model_names: Sequence[str], method: str,
             prompt_count: int = 16,
             critic_name: str | None = None) -> dict[str, object]:
    if method not in METHODS:
        raise ValueError(f"Unknown method: {method}")
    if not model_names:
        raise ValueError("At least one model is required")
    if method == "cma-evolution" and not critic_name:
        raise ValueError("cma-evolution requires --critic")

    device = torch.device(resolve_device(cfg.device))
    models = []
    diffusion = None
    for model_name in model_names:
        model, diffusion, _ = load_checkpoint(cfg, model_name, device)
        models.append(model)
    if diffusion is None:  # pragma: no cover - guarded above
        raise RuntimeError("No diffusion process built")
    critic = load_critic(cfg, critic_name, device) if critic_name else None

    prompts = held_out_prompts(prompt_count, cfg.seed)
    per_prompt: list[dict[str, object]] = []
    image_dir = Path(cfg.runs_dir) / name / "images"
    if cfg.save_images:
        image_dir.mkdir(parents=True, exist_ok=True)
    for index, prompt in enumerate(prompts):
        image, score = generate(
            cfg, method, models, diffusion, prompt, cfg.seed + index, critic=critic
        )
        image_path = None
        if cfg.save_images:
            from PIL import Image

            image_path = image_dir / f"{index:03d}.png"
            Image.fromarray(
                (
                    (image[0].detach().cpu().numpy().transpose(1, 2, 0) + 1.0)
                    * 127.5
                ).clip(0, 255).astype("uint8")
            ).save(image_path)
        per_prompt.append(
            {
                "prompt": prompt,
                "score": round(score, 4),
                "exact": score >= 0.8,
                "image": str(image_path) if image_path else None,
            }
        )

    scores = [float(item["score"]) for item in per_prompt]
    record: dict[str, object] = {
        "kind": "eval",
        "name": name,
        "method": method,
        "config": cfg.to_dict(),
        "models": list(model_names),
        "critic": critic_name,
        "prompt_count": prompt_count,
        "mean_score": round(sum(scores) / len(scores), 4),
        "exact_match_rate": round(
            sum(bool(item["exact"]) for item in per_prompt) / len(per_prompt), 4
        ),
        "per_prompt": per_prompt,
    }
    write_result(cfg, name, record)
    return record
