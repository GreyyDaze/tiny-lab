import tempfile
import unittest
from pathlib import Path

import torch

from tinylab.config import Config
from tinylab.training import load_checkpoint, train


class TrainingTests(unittest.TestCase):
    def test_train_save_and_load_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config(
                runs_dir=Path(tmp),
                image_size=16,
                timesteps=4,
                base_channels=8,
                batch_size=8,
                train_steps=2,
                device="cpu",
            )
            record = train(cfg, "tiny")
            self.assertEqual(record["name"], "tiny")
            model, diffusion, kind = load_checkpoint(
                cfg, "tiny", torch.device("cpu")
            )
            self.assertIsInstance(model, torch.nn.Module)
            self.assertEqual(kind, "base")
            self.assertEqual(diffusion.timesteps, 4)

    def test_program_checkpoint_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config(
                runs_dir=Path(tmp), image_size=16, timesteps=4, base_channels=8,
                batch_size=8, train_steps=2, device="cpu",
            )
            train(cfg, "program-model", model_kind="program")
            model, _, kind = load_checkpoint(
                cfg, "program-model", torch.device("cpu")
            )
            self.assertEqual(kind, "program")
            self.assertEqual(model.__class__.__name__, "ProgramUNet")
