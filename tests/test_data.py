import unittest

import numpy as np

from tinylab.data import (
    COND_DIM,
    PROGRAM_LEN,
    encode_program,
    encode_prompt,
    objects_for,
    parse_prompt,
    render,
    verify,
)


class DataTests(unittest.TestCase):
    def test_parse_prompt(self) -> None:
        objects = parse_prompt("red square left, blue circle right")
        self.assertEqual(objects, [("red", "square", "left"), ("blue", "circle", "right")])

    def test_parse_prompt_rejects_bad_chunk(self) -> None:
        with self.assertRaises(ValueError):
            parse_prompt("purple square left")

    def test_render_is_deterministic(self) -> None:
        objects = objects_for(3, seed=7)
        first = render(objects, 32)
        second = render(objects, 32)
        np.testing.assert_array_equal(first, second)
        self.assertEqual(first.shape, (3, 32, 32))

    def test_condition_shape(self) -> None:
        self.assertEqual(encode_prompt(objects_for(0)).shape, (COND_DIM,))

    def test_program_shape_and_count_token(self) -> None:
        program = encode_program(objects_for(0, seed=7))
        self.assertEqual(program.shape, (PROGRAM_LEN,))
        self.assertIn(program[0], (9, 10))

    def test_verifier_rewards_perfect_image(self) -> None:
        objects = objects_for(4, seed=7)
        self.assertAlmostEqual(verify(render(objects, 32), objects, 32), 1.0, places=5)

    def test_verifier_penalises_wrong_colour(self) -> None:
        objects = [("red", "square", "left")]
        wrong = [("green", "square", "left")]
        self.assertLess(verify(render(wrong, 32), objects, 32), 0.6)
