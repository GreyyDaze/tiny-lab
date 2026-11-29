"""Cross-verifier transfer and artifact inspection for saved run images."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .config import Config
from .data import parse_prompt
from .logging_utils import atomic_write_json
from .verifiers import _regions, score_image


def _load_run(cfg: Config, name: str) -> tuple[dict[str, Any], Path]:
    run_dir = Path(cfg.runs_dir) / name
    result_path = run_dir / "result.json"
    if not result_path.exists():
        raise FileNotFoundError(f"No result at {result_path}")
    return json.loads(result_path.read_text(encoding="utf-8")), run_dir


def rescore_run(cfg: Config, name: str, out_name: str,
                verifier_mode: str, variant: int = 1,
                ablate_count: bool = False, ablate_deceptive: bool = False,
                ablate_noise: bool = False,
                learned_critic: str = "rugged-critic") -> dict[str, Any]:
    """Re-score images from an existing run with a different verifier."""
    record, run_dir = _load_run(cfg, name)
    scorer_cfg = cfg.with_overrides(
        verifier_mode=verifier_mode, rugged_variant=variant,
        rugged_ablate_count=ablate_count,
        rugged_ablate_deceptive=ablate_deceptive,
        rugged_ablate_noise=ablate_noise,
        learned_critic=learned_critic,
    )
    scores: list[float] = []
    rows: list[dict[str, Any]] = []
    for item in record.get("per_prompt", []):
        image_path = item.get("image")
        if not image_path or not Path(image_path).exists():
            raise FileNotFoundError(
                f"Run {name} has no saved image for {item.get('prompt')!r}; "
                "re-run with --save-images"
            )
        image = np.asarray(
            Image.open(image_path).convert("RGB"), dtype=np.float32
        ).transpose(2, 0, 1) / 127.5 - 1.0
        prompt = str(item["prompt"])
        score = score_image(scorer_cfg, image, parse_prompt(prompt))
        scores.append(score)
        rows.append(
            {
                "prompt": prompt,
                "original_score": item.get("score"),
                "transferred_score": round(score, 4),
                "image": image_path,
            }
        )
    if not scores:
        raise ValueError(f"No scorable images in run {name}")
    summary: dict[str, Any] = {
        "kind": "rescore",
        "name": out_name,
        "source_run": name,
        "verifier_mode": verifier_mode,
        "rugged_variant": variant,
        "mean_transferred_score": round(float(np.mean(scores)), 4),
        "per_prompt": rows,
    }
    atomic_write_json(Path(cfg.runs_dir) / out_name / "rescore.json", summary)
    return summary


def inspect_run(cfg: Config, name: str) -> dict[str, Any]:
    """Measure artifact-like statistics on saved images."""
    record, _ = _load_run(cfg, name)
    rows: list[dict[str, Any]] = []
    for item in record.get("per_prompt", []):
        image_path = item.get("image")
        if not image_path or not Path(image_path).exists():
            continue
        array = np.asarray(
            Image.open(image_path).convert("RGB"), dtype=np.float32
        ).transpose(2, 0, 1) / 127.5 - 1.0
        rows.append(
            {
                "prompt": item["prompt"],
                "score": item.get("score"),
                "regions": _regions(array.max(axis=0) > 0.5),
                "background_variance": round(
                    float(array[:, array.max(axis=0) <= 0.5].var()), 4
                ),
                "saturation": round(float(np.abs(array).mean()), 4),
            }
        )
    if not rows:
        raise ValueError(f"No saved images in run {name}")
    summary: dict[str, Any] = {
        "kind": "inspect",
        "name": name,
        "mean_regions": round(float(np.mean([r["regions"] for r in rows])), 3),
        "mean_background_variance": round(
            float(np.mean([r["background_variance"] for r in rows])), 4
        ),
        "mean_saturation": round(
            float(np.mean([r["saturation"] for r in rows])), 4
        ),
        "per_prompt": rows,
    }
    atomic_write_json(Path(cfg.runs_dir) / name / "inspect.json", summary)
    return summary
