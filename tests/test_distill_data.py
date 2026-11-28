import json
import tempfile
import unittest
from pathlib import Path

from tinylab.distill_data import assemble_teacher, ingest_teacher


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

    def test_assemble_writes_sidecars_from_filename_and_folder(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            downloads = root / "downloads"
            model_dir = downloads / "seedream-5.0-pro"
            model_dir.mkdir(parents=True)
            (model_dir / "p01__01.png").write_bytes(b"image")
            catalog = root / "catalog.json"
            catalog.write_text(
                json.dumps([{"id": "p01", "prompt": "a red cube"}]),
                encoding="utf-8",
            )
            manifest = assemble_teacher(downloads, catalog, root / "dataset")
            self.assertEqual(manifest["count"], 1)
            self.assertEqual(manifest["samples"][0]["model"], "seedream-5.0-pro")
            sidecar = json.loads(
                (model_dir / "p01__01.json").read_text(encoding="utf-8")
            )
            self.assertEqual(sidecar["prompt"], "a red cube")
            self.assertEqual(sidecar["source"], "llm-arena")

    def test_assemble_rejects_bad_filename(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            downloads = root / "downloads"
            model_dir = downloads / "seedream-5.0-pro"
            model_dir.mkdir(parents=True)
            (model_dir / "random.png").write_bytes(b"image")
            catalog = root / "catalog.json"
            catalog.write_text(
                json.dumps([{"id": "p01", "prompt": "a red cube"}]),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                assemble_teacher(downloads, catalog, root / "dataset")
