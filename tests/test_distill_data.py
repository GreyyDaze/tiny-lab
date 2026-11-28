import json
import tempfile
import unittest
from pathlib import Path

from tinylab.distill_data import ingest_teacher


class DistillDataTests(unittest.TestCase):
    def _write_pair(self, root: Path, name: str, payload: dict[str, str],
                    content: bytes = b"fake-image") -> None:
        (root / f"{name}.png").write_bytes(content)
        (root / f"{name}.json").write_text(json.dumps(payload), encoding="utf-8")

    def test_ingest_deduplicates_and_records_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "downloads"
            source.mkdir()
            target = Path(tmp) / "dataset"
            sample = {"prompt": "a red cube", "model": "seedream-5-pro",
                      "source": "llm-arena"}
            self._write_pair(source, "one", sample)
            self._write_pair(source, "two", sample)
            manifest = ingest_teacher(source, target)
            self.assertEqual(manifest["count"], 1)
            recorded = manifest["samples"][0]
            self.assertEqual(recorded["prompt"], "a red cube")
            self.assertEqual(recorded["model"], "seedream-5-pro")
            self.assertTrue(Path(recorded["image"]).exists())

    def test_missing_sidecar_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "downloads"
            source.mkdir()
            (source / "lonely.png").write_bytes(b"image")
            with self.assertRaises(ValueError):
                ingest_teacher(source, Path(tmp) / "dataset")

    def test_empty_prompt_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "downloads"
            source.mkdir()
            self._write_pair(source, "bad", {"prompt": "   "})
            with self.assertRaises(ValueError):
                ingest_teacher(source, Path(tmp) / "dataset")
