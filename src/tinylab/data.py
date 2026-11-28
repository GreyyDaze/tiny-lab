"""Synthetic shape world and a programmatic verifier.

The verifier is an ORACLE PROXY for a learned VLM critic. It is only valid at
toy scale: it uses ground-truth masks, which a real critic does not have.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import torch
from torch.utils.data import Dataset

COLORS = ("red", "green", "blue")
SHAPES = ("square", "circle")
POSITIONS = ("left", "center", "right")

COLOR_VEC: dict[str, tuple[float, float, float]] = {
    "red": (1.0, -1.0, -1.0),
    "green": (-1.0, 1.0, -1.0),
    "blue": (-1.0, -1.0, 1.0),
}
POS_FRACTION = {"left": 0.25, "center": 0.5, "right": 0.75}
COND_DIM = 2 * (len(COLORS) + len(SHAPES) + len(POSITIONS)) + 2
PROGRAM_LEN = 1 + 3 * 2
TOKEN_PAD = 0
TOKEN_COLORS = {name: index + 1 for index, name in enumerate(COLORS)}
TOKEN_SHAPES = {name: len(COLORS) + index + 1 for index, name in enumerate(SHAPES)}
TOKEN_POSITIONS = {
    name: len(COLORS) + len(SHAPES) + index + 1
    for index, name in enumerate(POSITIONS)
}
TOKEN_COUNTS = {1: 9, 2: 10}
VOCAB_SIZE = 11
Object = tuple[str, str, str]


def parse_prompt(text: str) -> list[Object]:
    """Parse 'red square left, blue circle right' into structured objects."""
    objects: list[Object] = []
    for chunk in text.split(","):
        words = [word.strip().lower() for word in chunk.split()]
        color = next((word for word in words if word in COLORS), None)
        shape = next((word for word in words if word in SHAPES), None)
        position = next((word for word in words if word in POSITIONS), None)
        if color is None or shape is None or position is None:
            raise ValueError(f"Cannot parse prompt chunk: {chunk!r}")
        objects.append((color, shape, position))
    if not objects or len(objects) > 2:
        raise ValueError("A prompt must contain one or two objects")
    return objects


def sample_objects(rng: np.random.Generator) -> list[Object]:
    count = int(rng.integers(1, 3))
    positions = list(rng.choice(POSITIONS, size=count, replace=False))
    objects: list[Object] = []
    for position in positions:
        objects.append(
            (
                str(rng.choice(COLORS)),
                str(rng.choice(SHAPES)),
                str(position),
            )
        )
    return objects


def encode_prompt(objects: Iterable[Object]) -> np.ndarray:
    """Multi-hot condition vector: two object slots plus a count one-hot."""
    cond = np.zeros(COND_DIM, dtype=np.float32)
    items = list(objects)
    for slot, (color, shape, position) in enumerate(items[:2]):
        base = slot * (len(COLORS) + len(SHAPES) + len(POSITIONS))
        cond[base + COLORS.index(color)] = 1.0
        cond[base + len(COLORS) + SHAPES.index(shape)] = 1.0
        cond[base + len(COLORS) + len(SHAPES) + POSITIONS.index(position)] = 1.0
    cond[16 + len(items) - 1] = 1.0
    return cond


def encode_program(objects: Iterable[Object]) -> np.ndarray:
    """Discrete token program: count token, then one triple per object."""
    items = list(objects)
    tokens = [TOKEN_COUNTS[len(items)]]
    for color, shape, position in items:
        tokens.extend(
            [TOKEN_COLORS[color], TOKEN_SHAPES[shape], TOKEN_POSITIONS[position]]
        )
    while len(tokens) < PROGRAM_LEN:
        tokens.append(TOKEN_PAD)
    return np.asarray(tokens[:PROGRAM_LEN], dtype=np.int64)


def render(objects: Iterable[Object], size: int) -> np.ndarray:
    """Render objects into a (3, size, size) image in [-1, 1]."""
    image = np.full((3, size, size), -1.0, dtype=np.float32)
    ys, xs = np.mgrid[0:size, 0:size]
    radius = max(2, size // 6)
    for color, shape, position in objects:
        center = POS_FRACTION[position] * (size - 1)
        if shape == "square":
            mask = (np.abs(xs - center) <= radius) & (np.abs(ys - center) <= radius)
        elif shape == "circle":
            mask = (xs - center) ** 2 + (ys - center) ** 2 <= radius**2
        else:
            raise ValueError(f"Unknown shape: {shape}")
        for channel, value in enumerate(COLOR_VEC[color]):
            image[channel, mask] = value
    return image


def verify(image: np.ndarray | torch.Tensor, objects: Iterable[Object],
           size: int | None = None) -> float:
    """Score how well an image matches a prompt (oracle proxy, toy only)."""
    if isinstance(image, torch.Tensor):
        image = image.detach().cpu().numpy()
    image = np.asarray(image, dtype=np.float32)
    if image.ndim == 2:
        image = np.repeat(image[None], 3, axis=0)
    height, width = image.shape[-2:]
    if size is not None and (height, width) != (size, size):
        raise ValueError("Image size does not match the supplied size")
    ys, xs = np.mgrid[0:height, 0:width]
    radius = max(2, width // 6)
    scores: list[float] = []
    for color, shape, position in objects:
        center = POS_FRACTION[position] * (width - 1)
        if shape == "square":
            mask = (np.abs(xs - center) <= radius) & (np.abs(ys - center) <= radius)
        else:
            mask = (xs - center) ** 2 + (ys - center) ** 2 <= radius**2
        predicted = image[:, mask]
        target = np.asarray(COLOR_VEC[color], dtype=np.float32)[:, None]
        distance = float(np.abs(predicted - target).mean())
        scores.append(max(0.0, min(1.0, 1.0 - distance / 2.0)))
    return float(np.mean(scores))


def objects_for(index: int, seed: int = 7) -> list[Object]:
    """Recover the deterministic objects for dataset index `index`."""
    rng = np.random.default_rng(seed + index)
    return sample_objects(rng)


def format_prompt(objects: Iterable[Object]) -> str:
    return ", ".join(" ".join(obj) for obj in objects)


def held_out_prompts(count: int, seed: int) -> list[str]:
    """Prompts from indices never used for training."""
    return [format_prompt(objects_for(10_000 + index, seed)) for index in range(count)]


class ShapeDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Deterministic synthetic shape dataset; no files, no downloads."""

    def __init__(self, size: int, count: int, seed: int, image_size: int,
                 program: bool = False) -> None:
        self.size = size
        self.count = count
        self.seed = seed
        self.image_size = image_size
        self.program = program

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        objects = objects_for(index, self.seed)
        image = render(objects, self.image_size)
        condition = (
            encode_program(objects) if self.program else encode_prompt(objects)
        )
        return (
            torch.from_numpy(image),
            torch.from_numpy(condition),
        )
