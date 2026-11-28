import tempfile
import unittest
from pathlib import Path

import torch

from tinylab.config import Config
from tinylab.critic import TinyCritic, load_critic, train_critic


class CriticTests(unittest.TestCase):
    def test_train_save_and_load_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config(
                runs_dir=Path(tmp), image_size=16, base_channels=8,
                critic_steps=3, device="cpu",
            )
            record = train_critic(cfg, "toy-critic")
            self.assertEqual(record["name"], "toy-critic")
            critic = load_critic(cfg, "toy-critic", torch.device("cpu"))
            self.assertIsInstance(critic, TinyCritic)
            image = torch.zeros(1, 3, 16, 16)
            cond = torch.zeros(1, cfg.cond_dim)
            output = critic(image, cond)
            self.assertEqual(tuple(output.shape), (1,))
