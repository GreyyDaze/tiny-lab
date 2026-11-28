import unittest

import torch

from tinylab.config import Config
from tinylab.methods import PHASE_A_METHODS, PHASE_B_METHODS, generate
from tinylab.models import HyperUNet, ProgramUNet
from tinylab.models.toy_diffusion import Diffusion, ToyUNet


class MethodTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.cfg = Config(
            image_size=16,
            timesteps=4,
            base_channels=8,
            candidates=3,
            evolution_iterations=2,
            device="cpu",
        )
        self.diffusion = Diffusion(self.cfg, torch.device("cpu"))
        self.models = [ToyUNet(self.cfg).eval(), ToyUNet(self.cfg).eval()]

    def test_every_method_returns_image_and_finite_score(self) -> None:
        for method in PHASE_A_METHODS:
            with self.subTest(method=method):
                image, score = generate(
                    self.cfg, method, self.models, self.diffusion,
                    "red square left", seed=3,
                )
                self.assertEqual(tuple(image.shape), (1, 3, 16, 16))
                self.assertTrue(torch.isfinite(image).all())
                self.assertGreaterEqual(score, 0.0)
                self.assertLessEqual(score, 1.0)

    def test_phase_b_methods_need_matching_models(self) -> None:
        for method, model in (
            ("program", ProgramUNet(self.cfg).eval()),
            ("hyper", HyperUNet(self.cfg).eval()),
        ):
            with self.subTest(method=method):
                image, score = generate(
                    self.cfg, method, [model], self.diffusion,
                    "red square left", seed=3,
                )
                self.assertEqual(tuple(image.shape), (1, 3, 16, 16))
                self.assertGreaterEqual(score, 0.0)

    def test_phase_b_method_rejects_wrong_model(self) -> None:
        with self.assertRaises(ValueError):
            generate(self.cfg, "program", self.models[:1], self.diffusion,
                     "red square left", seed=1)

    def test_unknown_method_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            generate(self.cfg, "magic", self.models, self.diffusion,
                     "red square left", seed=1)

    def test_ensemble_requires_two_models(self) -> None:
        with self.assertRaises(ValueError):
            generate(self.cfg, "ensemble", self.models[:1], self.diffusion,
                     "red square left", seed=1)
