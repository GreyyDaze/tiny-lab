import unittest

from tinylab.cli import build_parser


class CliTests(unittest.TestCase):
    def test_kaggle_command_parses_without_heavy_imports(self) -> None:
        args = build_parser().parse_args(
            ["kaggle-evolve", "--name", "run1", "--prompt", "a red cube"]
        )
        self.assertEqual(args.command, "kaggle-evolve")
        self.assertEqual(args.name, "run1")
        self.assertEqual(args.iterations, 178)
        self.assertEqual(args.islands, 1)
        self.assertEqual(args.sigma, 1.5)

    def test_island_sweep_command_parses(self) -> None:
        args = build_parser().parse_args(
            ["sweep-island", "--name", "s", "--models", "base800",
             "--islands", "2", "--novelties", "0.8", "--children", "4"]
        )
        self.assertEqual(args.command, "sweep-island")
        self.assertEqual(args.islands, [2])

    def test_rescore_command_parses(self) -> None:
        args = build_parser().parse_args(
            ["rescore", "--run", "r", "--out", "o", "--verifier", "smooth"]
        )
        self.assertEqual(args.command, "rescore")

    def test_inspect_command_parses(self) -> None:
        args = build_parser().parse_args(["inspect-images", "--run", "r"])
        self.assertEqual(args.command, "inspect-images")

    def test_sana_check_command_parses(self) -> None:
        args = build_parser().parse_args(["sana-check"])
        self.assertEqual(args.command, "sana-check")

    def test_train_model_kind_is_registered(self) -> None:
        args = build_parser().parse_args(
            ["train", "--name", "p", "--model-kind", "program"]
        )
        self.assertEqual(args.model_kind, "program")
