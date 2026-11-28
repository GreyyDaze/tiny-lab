"""Hyperparameter sweeps for local method tuning."""

from __future__ import annotations

from typing import Sequence

from ..config import Config
from ..logging_utils import write_result
from .runner import evaluate


def sweep_evolution(cfg: Config, name: str, models: Sequence[str],
                    sigmas: Sequence[float], iterations: Sequence[int],
                    prompts: int) -> dict[str, object]:
    """Run evolution over a grid and write one structured summary."""
    runs: list[dict[str, object]] = []
    for sigma in sigmas:
        for count in iterations:
            if sigma < 0 or count < 1:
                raise ValueError("sigma must be non-negative and iterations positive")
            run_cfg = cfg.with_overrides(
                evolution_sigma=sigma, evolution_iterations=count
            )
            run_name = f"{name}_s{sigma:g}_i{count}"
            record = evaluate(run_cfg, run_name, models, "evolution", prompts)
            runs.append(
                {
                    "sigma": sigma,
                    "iterations": count,
                    "mean_score": record["mean_score"],
                    "exact_match_rate": record["exact_match_rate"],
                    "run_name": run_name,
                }
            )
    if not runs:
        raise ValueError("Sweep needs at least one sigma and one iteration count")
    best = max(runs, key=lambda item: float(item["mean_score"]))
    summary: dict[str, object] = {
        "kind": "sweep",
        "name": name,
        "method": "evolution",
        "config": cfg.to_dict(),
        "models": list(models),
        "prompts": prompts,
        "runs": runs,
        "best": best,
    }
    write_result(cfg, name, summary)
    return summary


def sweep_island(cfg: Config, name: str, models: Sequence[str],
                 islands: Sequence[int], novelties: Sequence[float],
                 children: Sequence[int], prompts: int) -> dict[str, object]:
    """Sweep island count, novelty threshold and crossover children."""
    runs: list[dict[str, object]] = []
    for island_count in islands:
        for novelty in novelties:
            for child_count in children:
                if island_count < 2 or child_count < 1:
                    raise ValueError("Invalid island sweep setting")
                run_cfg = cfg.with_overrides(
                    island_count=island_count,
                    island_novelty=novelty,
                    island_children=child_count,
                )
                run_name = f"{name}_i{island_count}_n{novelty:g}_c{child_count}"
                record = evaluate(run_cfg, run_name, models, "island-crossover", prompts)
                runs.append(
                    {
                        "islands": island_count,
                        "novelty": novelty,
                        "children": child_count,
                        "mean_score": record["mean_score"],
                        "exact_match_rate": record["exact_match_rate"],
                        "run_name": run_name,
                    }
                )
    if not runs:
        raise ValueError("Island sweep needs at least one setting")
    best = max(runs, key=lambda item: float(item["mean_score"]))
    summary: dict[str, object] = {
        "kind": "sweep",
        "name": name,
        "method": "island-crossover",
        "config": cfg.to_dict(),
        "models": list(models),
        "prompts": prompts,
        "runs": runs,
        "best": best,
    }
    write_result(cfg, name, summary)
    return summary
