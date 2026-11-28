"""Collect and compare all evaluation results under the runs directory."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def collect(runs_dir: Path) -> list[dict[str, Any]]:
    """Read every runs/<name>/result.json that is an evaluation record."""
    results: list[dict[str, Any]] = []
    if not runs_dir.exists():
        return results
    for result_file in sorted(runs_dir.glob("*/result.json")):
        try:
            payload = json.loads(result_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if payload.get("kind") != "eval":
            continue
        results.append(
            {
                "name": payload.get("name", result_file.parent.name),
                "method": payload.get("method", "unknown"),
                "mean_score": float(payload.get("mean_score", 0.0)),
                "exact_match_rate": float(payload.get("exact_match_rate", 0.0)),
                "prompts": int(payload.get("prompt_count", 0)),
            }
        )
    return results


def format_table(results: list[dict[str, Any]]) -> str:
    """Return a plain-text comparison table sorted by mean score."""
    ordered = sorted(results, key=lambda item: item["mean_score"], reverse=True)
    rows = ["name                 method        mean    exact   prompts"]
    for item in ordered:
        rows.append(
            f"{item['name']:<20} {item['method']:<13} "
            f"{item['mean_score']:.4f}  {item['exact_match_rate']:>5.1%}  {item['prompts']:>7}"
        )
    return "\n".join(rows)
