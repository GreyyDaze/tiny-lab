"""Central configuration for reproducible toy experiments."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch


@dataclass(frozen=True)
class Config:
    """All tunable values. Method bodies must receive a Config, not literals."""

    seed: int = 7
    image_size: int = 32
    channels: int = 3
    base_channels: int = 16
    cond_dim: int = 18
    cond_emb_dim: int = 32
    time_dim: int = 16
    timesteps: int = 60
    batch_size: int = 64
    train_steps: int = 200
    lr: float = 2e-3
    weight_decay: float = 1e-6
    device: str = "auto"
    candidates: int = 8
    gate: float = 0.5
    evolution_iterations: int = 6
    evolution_sigma: float = 0.5
    cma_dim: int = 24
    cma_population: int = 8
    cma_generations: int = 2
    critic_steps: int = 600
    gradient_steps: int = 6
    gradient_lr: float = 0.05
    anneal_final: float = 0.3
    genetic_population: int = 8
    genetic_generations: int = 4
    genetic_sigma: float = 0.8
    dps_lr: float = 0.5
    dps_candidates: int = 4
    ensemble_critic_weight: float = 0.3
    memory_threshold: float = 0.8
    guidance_scales: tuple[float, ...] = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
    guidance_candidates: int = 0
    guidance_start: float = 1.0
    guidance_end: float = 0.0
    guidance_step: float = 0.05
    rugged_variant: int = 1
    rugged_ablate_count: bool = False
    rugged_ablate_deceptive: bool = False
    rugged_ablate_noise: bool = False
    save_images: bool = False
    learned_critic: str = "rugged-critic"
    rtpd_particles: int = 8
    rtpd_blocks: int = 4
    rtpd_temperature: float = 0.05
    rtpd_jitter: float = 0.3
    rrd_particles: int = 8
    rrd_blocks: int = 4
    rrd_threshold: float = 0.05
    rrd_jitter: float = 0.3
    rrd_rewind_alpha: float = 0.7
    rrd_late_start: int = 2
    crossover_elites: int = 3
    crossover_final_fraction: float = 0.2
    crossover_sigma: float = 0.6
    island_count: int = 3
    island_elites: int = 2
    island_novelty: float = 0.9
    island_children: int = 8
    island_sigma: float = 0.6
    fe_momentum: float = 0.8
    fe_success_boost: float = 0.05
    fe_fail_shrink: float = 0.1
    fe_velocity_damp: float = 0.5
    fe_sigma_min: float = 0.05
    fe_sigma_max: float = 3.0
    verifier_mode: str = "smooth"
    data_dir: Path = Path("data")
    runs_dir: Path = Path("runs")

    def __post_init__(self) -> None:
        if self.seed < 0:
            raise ValueError("seed must be non-negative")
        if self.timesteps < 2:
            raise ValueError("timesteps must be at least 2")
        if self.batch_size < 1 or self.train_steps < 1:
            raise ValueError("batch_size and train_steps must be positive")
        if self.candidates < 1 or self.evolution_iterations < 0:
            raise ValueError("candidates must be positive and iterations non-negative")
        if not 0.0 <= self.gate <= 1.0:
            raise ValueError("gate must be between 0 and 1")
        if self.evolution_sigma < 0.0:
            raise ValueError("evolution_sigma must be non-negative")
        if self.cma_dim < 2 or self.cma_population < 4 or self.cma_generations < 1:
            raise ValueError("CMA settings are invalid")
        if self.critic_steps < 1:
            raise ValueError("critic_steps must be positive")
        if self.gradient_steps < 1 or self.gradient_lr <= 0:
            raise ValueError("gradient settings must be positive")
        if not 0.0 < self.anneal_final <= 1.0:
            raise ValueError("anneal_final must be between 0 and 1")
        if self.genetic_population < 4 or self.genetic_generations < 1:
            raise ValueError("genetic settings are invalid")
        if self.dps_lr <= 0 or self.dps_candidates < 1:
            raise ValueError("DPS settings must be positive")
        if not 0.0 <= self.ensemble_critic_weight <= 1.0:
            raise ValueError("ensemble_critic_weight must be between 0 and 1")
        if not -1.0 <= self.memory_threshold <= 1.0:
            raise ValueError("memory_threshold must be between -1 and 1")
        if not self.guidance_scales:
            raise ValueError("guidance_scales cannot be empty")
        if self.guidance_candidates < 0:
            raise ValueError("guidance_candidates must be non-negative")
        if self.guidance_step <= 0:
            raise ValueError("guidance_step must be positive")
        if self.rugged_variant not in (1, 2):
            raise ValueError("rugged_variant must be 1 or 2")
        if self.rtpd_particles < 2 or self.rtpd_blocks < 1:
            raise ValueError("RTPD particles and blocks must be positive")
        if self.rtpd_temperature <= 0 or self.rtpd_jitter < 0:
            raise ValueError("RTPD temperature must be positive and jitter non-negative")
        if self.rrd_particles < 2 or self.rrd_blocks < 1:
            raise ValueError("RRD particles and blocks must be positive")
        if self.rrd_threshold < 0 or self.rrd_jitter < 0:
            raise ValueError("RRD threshold and jitter must be non-negative")
        if not 0.0 <= self.rrd_rewind_alpha <= 1.0:
            raise ValueError("rrd_rewind_alpha must be between 0 and 1")
        if self.crossover_elites < 2:
            raise ValueError("crossover_elites must be at least 2")
        if not 0.0 < self.crossover_final_fraction < 1.0:
            raise ValueError("crossover_final_fraction must be between 0 and 1")
        if self.crossover_sigma < 0:
            raise ValueError("crossover_sigma must be non-negative")
        if self.island_count < 2 or self.island_elites < 1:
            raise ValueError("island settings are invalid")
        if not -1.0 <= self.island_novelty <= 1.0:
            raise ValueError("island_novelty must be between -1 and 1")
        if self.island_children < 1 or self.island_sigma < 0:
            raise ValueError("island children must be positive and sigma non-negative")
        if not 0.0 <= self.fe_momentum <= 1.0:
            raise ValueError("fe_momentum must be between 0 and 1")
        if not 0.0 <= self.fe_success_boost < 1.0:
            raise ValueError("fe_success_boost must be between 0 and 1")
        if not 0.0 <= self.fe_fail_shrink < 1.0:
            raise ValueError("fe_fail_shrink must be between 0 and 1")
        if not 0.0 <= self.fe_velocity_damp <= 1.0:
            raise ValueError("fe_velocity_damp must be between 0 and 1")
        if not 0.0 < self.fe_sigma_min < self.fe_sigma_max:
            raise ValueError("FE sigma bounds are invalid")
        if self.verifier_mode not in {"smooth", "rugged", "random", "learned"}:
            raise ValueError("verifier_mode must be smooth/rugged/random/learned")

    def with_overrides(self, **changes: object) -> "Config":
        return replace(self, **changes)

    def to_dict(self) -> dict[str, object]:
        raw = asdict(self)
        raw["data_dir"] = str(self.data_dir)
        raw["runs_dir"] = str(self.runs_dir)
        return raw


def resolve_device(name: str) -> str:
    """Resolve a device name without silently falling back."""
    if name == "auto":
        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"
    if name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but not available")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    if name not in {"cpu", "mps", "cuda"}:
        raise ValueError(f"Unknown device: {name}")
    return name


def run_path(cfg: Config, name: str) -> Path:
    return cfg.runs_dir / name
