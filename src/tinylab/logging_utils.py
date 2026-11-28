"""Atomic, structured run logging."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any


def atomic_write_json(path: Path, payload: dict[str, Any]) -> Path:
    """Write JSON atomically so interrupted runs never leave half a record."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    return path


def write_result(cfg: Any, name: str, record: dict[str, Any]) -> Path:
    """Write a result record into runs/<name>/result.json."""
    target = Path(cfg.runs_dir) / name / "result.json"
    return atomic_write_json(target, record)
