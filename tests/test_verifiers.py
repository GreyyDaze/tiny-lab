import unittest

from tinylab.config import Config
from tinylab.data import objects_for, render, verify
from tinylab.verifiers import rugged_verify, score_image


class VerifierTests(unittest.TestCase):
    def test_rugged_is_deterministic(self) -> None:
        objects = objects_for(5, seed=7)
        image = render(objects, 32)
        self.assertEqual(rugged_verify(image, objects, 32), rugged_verify(image, objects, 32))

    def test_perfect_image_scores_high(self) -> None:
        objects = objects_for(5, seed=7)
        image = render(objects, 32)
        self.assertGreater(rugged_verify(image, objects, 32), 0.8)

    def test_wrong_prompt_scores_lower(self) -> None:
        objects = objects_for(5, seed=7)
        wrong = objects_for(6, seed=7)
        image = render(objects, 32)
        self.assertLess(
            rugged_verify(image, wrong, 32),
            rugged_verify(image, objects, 32),
        )

    def test_ablation_removes_count_penalty(self) -> None:
        objects = objects_for(5, seed=7)
        wrong = objects_for(6, seed=7)
        image = render(objects, 32)
        with_penalty = rugged_verify(image, wrong, 32)
        without = rugged_verify(image, wrong, 32, ablate_count=True)
        self.assertGreaterEqual(without, with_penalty)

    def test_random_verifier_is_deterministic(self) -> None:
        from tinylab.verifiers import random_verify

        image = render(objects_for(5, seed=7), 32)
        self.assertEqual(random_verify(image), random_verify(image))

    def test_dispatch_uses_rugged_mode(self) -> None:
        objects = objects_for(5, seed=7)
        wrong = objects_for(6, seed=7)
        image = render(wrong, 32)
        cfg = Config(verifier_mode="rugged")
        self.assertEqual(score_image(cfg, image, objects), rugged_verify(image, objects, 32))
        self.assertNotEqual(score_image(Config(), image, objects), rugged_verify(image, objects, 32))
