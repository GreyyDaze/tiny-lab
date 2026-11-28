import unittest

from tinylab.config import Config, resolve_device


class ConfigTests(unittest.TestCase):
    def test_resolve_cpu(self) -> None:
        self.assertEqual(resolve_device("cpu"), "cpu")

    def test_reject_unknown_device(self) -> None:
        with self.assertRaises(ValueError):
            resolve_device("tpu")

    def test_to_dict_is_serialisable(self) -> None:
        payload = Config(seed=11).to_dict()
        self.assertEqual(payload["seed"], 11)
        self.assertIsInstance(payload["runs_dir"], str)
