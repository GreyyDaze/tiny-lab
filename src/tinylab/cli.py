"""Command-line dispatch only. All logic lives in the package modules."""

from __future__ import annotations

import argparse

from .config import Config
from .eval import collect, evaluate, format_table
from .methods import METHODS
from .training import train


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tinylab", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="train a toy diffusion model")
    p_train.add_argument("--name", required=True)
    p_train.add_argument("--seed", type=int, default=7)
    p_train.add_argument("--steps", type=int, default=200)
    p_train.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])

    p_eval = sub.add_parser("eval", help="evaluate a generation method")
    p_eval.add_argument("--name", required=True)
    p_eval.add_argument("--models", nargs="+", required=True)
    p_eval.add_argument("--method", required=True, choices=METHODS)
    p_eval.add_argument("--prompts", type=int, default=16)
    p_eval.add_argument("--candidates", type=int, default=8)
    p_eval.add_argument("--gate", type=float, default=0.5)
    p_eval.add_argument("--iterations", type=int, default=6)
    p_eval.add_argument("--seed", type=int, default=7)
    p_eval.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])

    sub.add_parser("report", help="compare all recorded evaluations")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "train":
        cfg = Config(seed=args.seed, train_steps=args.steps, device=args.device)
        record = train(cfg, args.name)
        print(
            f"trained {args.name}: final loss {record['final_loss']:.4f}, "
            f"checkpoint {record['checkpoint']}"
        )
        return
    if args.command == "report":
        results = collect(Config().runs_dir)
        print(format_table(results) if results else "No evaluations recorded yet")
        return

    cfg = Config(
        seed=args.seed,
        device=args.device,
        candidates=args.candidates,
        gate=args.gate,
        evolution_iterations=args.iterations,
    )
    record = evaluate(cfg, args.name, args.models, args.method, args.prompts)
    print(
        f"{args.method}: mean score {record['mean_score']:.4f}, "
        f"exact match {record['exact_match_rate']:.2%} "
        f"({record['prompt_count']} held-out prompts)"
    )


if __name__ == "__main__":
    main()
