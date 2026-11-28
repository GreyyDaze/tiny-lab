"""Ingest teacher-generated images exported from LLM Arena or similar tools.

Each image must have a same-named JSON sidecar containing the exact prompt:

    {
      "prompt": "a red cube on a blue sphere, studio light",
      "model": "seedream-5-pro",
      "source": "llm-arena"
    }

If a blind arena hides the model name, use "model": "unknown" and keep the
source. Provenance is never silently guessed.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .logging_utils import atomic_write_json

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}


@dataclass(frozen=True)
class TeacherSample:
    image: str
    prompt: str
    model: str
    source: str
    sha256: str


def _copy_atomic(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), suffix=target.suffix)
    os.close(fd)
    try:
        shutil.copyfile(source, tmp_name)
        os.replace(tmp_name, target)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def ingest_teacher(input_dir: Path, out_dir: Path) -> dict[str, Any]:
    """Validate, deduplicate and index teacher images with their prompts."""
    source_dir = Path(input_dir)
    target_dir = Path(out_dir)
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Teacher input directory not found: {source_dir}")
    target_dir.mkdir(parents=True, exist_ok=True)
    image_dir = target_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    samples: list[TeacherSample] = []
    seen: set[str] = set()
    for image_path in sorted(source_dir.rglob("*")):
        if image_path.suffix.lower() not in IMAGE_SUFFIXES or not image_path.is_file():
            continue
        sidecar = image_path.with_suffix(".json")
        if not sidecar.exists():
            raise ValueError(f"Missing prompt sidecar for {image_path.name}")
        payload = json.loads(sidecar.read_text(encoding="utf-8"))
        prompt = str(payload.get("prompt", "")).strip()
        if not prompt:
            raise ValueError(f"Empty prompt in {sidecar.name}")
        digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        stored_name = f"{digest[:16]}{image_path.suffix.lower()}"
        _copy_atomic(image_path, image_dir / stored_name)
        samples.append(
            TeacherSample(
                image=str(image_dir / stored_name),
                prompt=prompt,
                model=str(payload.get("model", "unknown")),
                source=str(payload.get("source", "llm-arena")),
                sha256=digest,
            )
        )

    if not samples:
        raise ValueError(f"No teacher images found in {source_dir}")
    manifest = {
        "kind": "teacher-manifest",
        "count": len(samples),
        "samples": [asdict(sample) for sample in samples],
    }
    atomic_write_json(target_dir / "manifest.json", manifest)
    return manifest


def load_catalog(catalog_path: Path) -> dict[str, str]:
    """Load prompt_id -> exact prompt text from a JSON catalog."""
    payload = json.loads(Path(catalog_path).read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("Prompt catalog must be a JSON list")
    catalog: dict[str, str] = {}
    for entry in payload:
        prompt_id = str(entry.get("id", "")).strip()
        prompt = str(entry.get("prompt", "")).strip()
        if not prompt_id or not prompt:
            raise ValueError("Every catalog entry needs id and prompt")
        catalog[prompt_id] = prompt
    if not catalog:
        raise ValueError("Prompt catalog is empty")
    return catalog


def assemble_teacher(downloads_dir: Path, catalog_path: Path,
                     out_dir: Path) -> dict[str, Any]:
    """Write sidecars for `<prompt_id>__<n>.<ext>` files and index everything.

    Model provenance comes from the subfolder name; prompt text comes from the
    catalog. Existing sidecars are left untouched.
    """
    root = Path(downloads_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Downloads directory not found: {root}")
    catalog = load_catalog(catalog_path)
    for model_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        for image_path in sorted(
            path for path in model_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        ):
            parts = image_path.stem.split("__")
            if len(parts) != 2 or not parts[1].isdigit():
                raise ValueError(
                    f"Expected <prompt_id>__<number> filename, got {image_path.name}"
                )
            prompt_id = parts[0]
            if prompt_id not in catalog:
                raise ValueError(f"Unknown prompt id {prompt_id!r} in {image_path.name}")
            sidecar = image_path.with_suffix(".json")
            if sidecar.exists():
                continue
            atomic_write_json(
                sidecar,
                {
                    "prompt": catalog[prompt_id],
                    "model": model_dir.name,
                    "source": "llm-arena",
                },
            )
    return ingest_teacher(root, out_dir)
