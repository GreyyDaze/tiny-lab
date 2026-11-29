"""Verifier dispatch: smooth oracle vs rugged hard-mode verifier."""

from __future__ import annotations

import hashlib

import numpy as np
import torch

from .config import Config
from .data import COLOR_VEC, POS_FRACTION, Object, verify


def _as_image(image: np.ndarray | torch.Tensor) -> np.ndarray:
    if isinstance(image, torch.Tensor):
        image = image.detach().cpu().numpy()
    array = np.asarray(image, dtype=np.float32)
    if array.ndim == 4:
        array = array[0]
    if array.ndim == 2:
        array = np.repeat(array[None], 3, axis=0)
    return array


def _regions(mask: np.ndarray, min_area: int = 3) -> int:
    """Count 4-connected True regions with a small explicit flood fill."""
    height, width = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    count = 0
    for start_y, start_x in zip(*np.nonzero(mask)):
        if visited[start_y, start_x]:
            continue
        stack = [(int(start_y), int(start_x))]
        visited[start_y, start_x] = True
        area = 0
        while stack:
            y, x = stack.pop()
            area += 1
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= ny < height and 0 <= nx < width and mask[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = True
                    stack.append((ny, nx))
        if area >= min_area:
            count += 1
    return count


def rugged_verify(image: np.ndarray | torch.Tensor, objects: list[Object],
                  size: int, variant: int = 1) -> float:
    """Hard-mode verifier: non-linear, deceptive, noisy, count-sensitive."""
    array = _as_image(image)
    base = verify(array, objects, size)
    height, width = array.shape[-2:]

    colored = array.max(axis=0) > 0.5
    detected = _regions(colored)
    count_coefficient = 0.05 if variant == 1 else 0.08
    deceptive_penalty = 0.08 if variant == 1 else 0.10
    far_penalty = 0.03 if variant == 1 else 0.04
    outside_cap = 0.05 if variant == 1 else 0.08
    salt = b"v1" if variant == 1 else b"v2"
    penalties = count_coefficient * abs(detected - len(objects))

    ys, xs = np.mgrid[0:height, 0:width]
    radius = max(2, width // 6)
    union = np.zeros((height, width), dtype=bool)
    for color, shape, position in objects:
        center = POS_FRACTION[position] * (width - 1)
        if shape == "square":
            mask = (np.abs(xs - center) <= radius) & (np.abs(ys - center) <= radius)
        else:
            mask = (xs - center) ** 2 + (ys - center) ** 2 <= radius**2
        union |= mask
        target = np.asarray(COLOR_VEC[color], dtype=np.float32)[:, None]
        distance = float(np.abs(array[:, mask] - target).mean())
        # Deceptive band: almost-right images are punished harder than rough ones.
        if 0.03 < distance < 0.25:
            penalties += deceptive_penalty
        elif distance >= 0.25:
            penalties += far_penalty

    outside = array[:, ~union]
    if outside.size:
        penalties += min(outside_cap, float(outside.var()))

    digest = hashlib.sha256(
        salt + array.tobytes() + repr(objects).encode("utf-8")
    ).digest()
    noise = (int.from_bytes(digest[:4], "big") % 101 - 50) / 1000.0
    score = base * (1.0 - min(0.6, penalties)) + noise
    return float(np.clip(score, 0.0, 1.0))


def score_image(cfg: Config, image: np.ndarray | torch.Tensor,
                objects: list[Object]) -> float:
    if cfg.verifier_mode == "rugged":
        return rugged_verify(image, objects, cfg.image_size, cfg.rugged_variant)
    if cfg.verifier_mode == "smooth":
        return verify(_as_image(image), objects, cfg.image_size)
    raise ValueError(f"Unknown verifier mode: {cfg.verifier_mode}")
