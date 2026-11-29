"""Command-line dispatch only. All logic lives in the package modules."""

from __future__ import annotations

import argparse

from pathlib import Path

from .config import Config
from .critic import train_critic
from .distill_data import assemble_teacher, ingest_teacher
from .eval import collect, evaluate, format_table, sweep_evolution, sweep_island
from .kaggle import (
    DEFAULT_CLIP_MODEL,
    DEFAULT_SANA_MODEL,
    check_sana_import,
    run_kaggle_evolution,
)
from .methods import METHODS
from .training import MODEL_KINDS, train


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tinylab", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="train a toy diffusion model")
    p_train.add_argument("--name", required=True)
    p_train.add_argument("--seed", type=int, default=7)
    p_train.add_argument("--steps", type=int, default=200)
    p_train.add_argument("--model-kind", default="base", choices=sorted(MODEL_KINDS))
    p_train.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])

    p_critic = sub.add_parser("train-critic", help="train the toy learned critic")
    p_critic.add_argument("--name", required=True)
    p_critic.add_argument("--steps", type=int, default=600)
    p_critic.add_argument("--seed", type=int, default=7)
    p_critic.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])

    p_rugged_critic = sub.add_parser("train-rugged-critic", help="train CNN critic on rugged labels")
    p_rugged_critic.add_argument("--name", default="rugged-critic")
    p_rugged_critic.add_argument("--steps", type=int, default=1500)
    p_rugged_critic.add_argument("--samples", type=int, default=1500)
    p_rugged_critic.add_argument("--seed", type=int, default=7)
    p_rugged_critic.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])

    p_eval = sub.add_parser("eval", help="evaluate a generation method")
    p_eval.add_argument("--name", required=True)
    p_eval.add_argument("--models", nargs="+", required=True)
    p_eval.add_argument("--method", required=True, choices=METHODS)
    p_eval.add_argument("--prompts", type=int, default=16)
    p_eval.add_argument("--candidates", type=int, default=8)
    p_eval.add_argument("--gate", type=float, default=0.5)
    p_eval.add_argument("--iterations", type=int, default=6)
    p_eval.add_argument("--sigma", type=float, default=0.5)
    p_eval.add_argument("--critic", default=None, help="critic checkpoint name for cma-evolution")
    p_eval.add_argument("--cma-dim", type=int, default=24)
    p_eval.add_argument("--cma-population", type=int, default=8)
    p_eval.add_argument("--cma-generations", type=int, default=2)
    p_eval.add_argument("--gradient-steps", type=int, default=6)
    p_eval.add_argument("--gradient-lr", type=float, default=0.05)
    p_eval.add_argument("--anneal-final", type=float, default=0.3)
    p_eval.add_argument("--genetic-generations", type=int, default=4)
    p_eval.add_argument("--dps-lr", type=float, default=0.5)
    p_eval.add_argument("--dps-candidates", type=int, default=4)
    p_eval.add_argument("--ensemble-weight", type=float, default=0.3)
    p_eval.add_argument("--memory-threshold", type=float, default=0.8)
    p_eval.add_argument("--guidance-scales", nargs="+", type=float,
                        default=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    p_eval.add_argument("--guidance-candidates", type=int, default=0)
    p_eval.add_argument("--guidance-start", type=float, default=1.0)
    p_eval.add_argument("--guidance-end", type=float, default=0.0)
    p_eval.add_argument("--guidance-step", type=float, default=0.05)
    p_eval.add_argument("--rugged-variant", type=int, choices=[1, 2], default=1)
    p_eval.add_argument("--rtpd-particles", type=int, default=8)
    p_eval.add_argument("--rtpd-blocks", type=int, default=4)
    p_eval.add_argument("--rtpd-temperature", type=float, default=0.05)
    p_eval.add_argument("--rtpd-jitter", type=float, default=0.3)
    p_eval.add_argument("--rrd-particles", type=int, default=8)
    p_eval.add_argument("--rrd-blocks", type=int, default=4)
    p_eval.add_argument("--rrd-threshold", type=float, default=0.05)
    p_eval.add_argument("--rrd-jitter", type=float, default=0.3)
    p_eval.add_argument("--rrd-alpha", type=float, default=0.7)
    p_eval.add_argument("--rrd-late-start", type=int, default=2)
    p_eval.add_argument("--crossover-elites", type=int, default=3)
    p_eval.add_argument("--crossover-final-fraction", type=float, default=0.2)
    p_eval.add_argument("--crossover-sigma", type=float, default=0.6)
    p_eval.add_argument("--island-count", type=int, default=3)
    p_eval.add_argument("--island-elites", type=int, default=2)
    p_eval.add_argument("--island-novelty", type=float, default=0.9)
    p_eval.add_argument("--island-children", type=int, default=8)
    p_eval.add_argument("--island-sigma", type=float, default=0.6)
    p_eval.add_argument("--fe-momentum", type=float, default=0.8)
    p_eval.add_argument("--fe-success-boost", type=float, default=0.05)
    p_eval.add_argument("--fe-fail-shrink", type=float, default=0.1)
    p_eval.add_argument("--fe-velocity-damp", type=float, default=0.5)
    p_eval.add_argument("--verifier", choices=["smooth", "rugged", "random", "learned"], default="smooth")
    p_eval.add_argument("--rugged-ablate-count", action="store_true")
    p_eval.add_argument("--rugged-ablate-deceptive", action="store_true")
    p_eval.add_argument("--rugged-ablate-noise", action="store_true")
    p_eval.add_argument("--save-images", action="store_true")
    p_eval.add_argument("--learned-critic", default="rugged-critic")
    p_eval.add_argument("--seed", type=int, default=7)
    p_eval.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])

    p_sweep = sub.add_parser("sweep", help="sweep evolution hyperparameters")
    p_sweep.add_argument("--name", required=True)
    p_sweep.add_argument("--models", nargs="+", required=True)
    p_sweep.add_argument("--sigmas", nargs="+", type=float, required=True)
    p_sweep.add_argument("--iterations", nargs="+", type=int, required=True)
    p_sweep.add_argument("--prompts", type=int, default=8)
    p_sweep.add_argument("--seed", type=int, default=7)
    p_sweep.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])

    p_island_sweep = sub.add_parser("sweep-island", help="sweep island crossover settings")
    p_island_sweep.add_argument("--name", required=True)
    p_island_sweep.add_argument("--models", nargs="+", required=True)
    p_island_sweep.add_argument("--islands", nargs="+", type=int, required=True)
    p_island_sweep.add_argument("--novelties", nargs="+", type=float, required=True)
    p_island_sweep.add_argument("--children", nargs="+", type=int, required=True)
    p_island_sweep.add_argument("--iterations", type=int, default=56)
    p_island_sweep.add_argument("--prompts", type=int, default=16)
    p_island_sweep.add_argument("--seed", type=int, default=7)
    p_island_sweep.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])

    p_kaggle = sub.add_parser("kaggle-evolve", help="run latent evolution on SANA (Kaggle GPU)")
    p_kaggle.add_argument("--name", required=True)
    p_kaggle.add_argument("--prompt", required=True)
    p_kaggle.add_argument("--out-dir", default="data")
    p_kaggle.add_argument("--model", default=DEFAULT_SANA_MODEL)
    p_kaggle.add_argument("--clip", default=DEFAULT_CLIP_MODEL)
    p_kaggle.add_argument("--iterations", type=int, default=178)
    p_kaggle.add_argument("--sigma", type=float, default=1.5)
    p_kaggle.add_argument("--steps", type=int, default=20)
    p_kaggle.add_argument("--height", type=int, default=1024)
    p_kaggle.add_argument("--width", type=int, default=1024)
    p_kaggle.add_argument("--seed", type=int, default=7)
    p_kaggle.add_argument("--low-memory", action="store_true")
    p_kaggle.add_argument("--islands", type=int, default=1)
    p_kaggle.add_argument("--island-children", type=int, default=8)
    p_kaggle.add_argument("--island-novelty", type=float, default=0.9)
    p_kaggle.add_argument("--method", choices=["evolution", "best-of-n", "guidance-scale", "island-crossover"], default="evolution")
    p_kaggle.add_argument("--candidates", type=int, default=179)
    p_kaggle.add_argument("--guidance-candidates", type=int, default=179)
    p_kaggle.add_argument("--guidance-start", type=float, default=4.0)
    p_kaggle.add_argument("--guidance-end", type=float, default=8.0)

    p_assemble = sub.add_parser(
        "assemble-teacher", help="write sidecars and index arena downloads"
    )
    p_assemble.add_argument("--downloads", default="images")
    p_assemble.add_argument("--catalog", default="docs/teacher_prompts.json")
    p_assemble.add_argument("--out", default="data/teacher")

    p_ingest = sub.add_parser("ingest-teacher", help="index downloaded teacher images")
    p_ingest.add_argument("--input", required=True, help="folder with images + JSON sidecars")
    p_ingest.add_argument("--out", required=True, help="output dataset folder")

    sub.add_parser("sana-check", help="verify SanaPipeline imports locally")
    p_rescore = sub.add_parser("rescore", help="re-score saved images with another verifier")
    p_rescore.add_argument("--run", required=True)
    p_rescore.add_argument("--out", required=True)
    p_rescore.add_argument("--verifier", choices=["smooth", "rugged", "random", "learned"], required=True)
    p_rescore.add_argument("--variant", type=int, choices=[1, 2], default=1)
    p_rescore.add_argument("--ablate-count", action="store_true")
    p_rescore.add_argument("--ablate-deceptive", action="store_true")
    p_rescore.add_argument("--ablate-noise", action="store_true")
    p_rescore.add_argument("--learned-critic", default="rugged-critic")
    p_rescore.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])

    p_inspect = sub.add_parser("inspect-images", help="measure artifacts in saved run images")
    p_inspect.add_argument("--run", required=True)

    sub.add_parser("report", help="compare all recorded evaluations")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "train":
        cfg = Config(seed=args.seed, train_steps=args.steps, device=args.device)
        record = train(cfg, args.name, model_kind=args.model_kind)
        print(
            f"trained {args.name}: final loss {record['final_loss']:.4f}, "
            f"checkpoint {record['checkpoint']}"
        )
        return
    if args.command == "train-critic":
        cfg = Config(seed=args.seed, critic_steps=args.steps, device=args.device)
        record = train_critic(cfg, args.name)
        print(
            f"trained critic {args.name}: final loss {record['final_loss']:.4f}, "
            f"checkpoint {record['checkpoint']}"
        )
        return
    if args.command == "train-rugged-critic":
        from .critic import train_rugged_critic

        cfg = Config(seed=args.seed, device=args.device)
        record = train_rugged_critic(cfg, args.name, args.steps, args.samples)
        print(
            f"trained rugged critic {args.name}: final loss "
            f"{record['final_loss']:.4f}, checkpoint {record['checkpoint']}"
        )
        return
    if args.command == "report":
        results = collect(Config().runs_dir)
        print(format_table(results) if results else "No evaluations recorded yet")
        return
    if args.command == "rescore":
        from .analysis import rescore_run

        cfg = Config(device=args.device)
        summary = rescore_run(
            cfg, args.run, args.out, args.verifier, args.variant,
            args.ablate_count, args.ablate_deceptive, args.ablate_noise,
            args.learned_critic,
        )
        print(
            f"rescore mean {summary['mean_transferred_score']:.4f} "
            f"({args.verifier}, variant {args.variant})"
        )
        return
    if args.command == "inspect-images":
        from .analysis import inspect_run

        summary = inspect_run(Config(), args.run)
        print(
            f"{args.run}: regions {summary['mean_regions']}, "
            f"background variance {summary['mean_background_variance']}, "
            f"saturation {summary['mean_saturation']}"
        )
        return
    if args.command == "sweep":
        cfg = Config(seed=args.seed, device=args.device)
        summary = sweep_evolution(
            cfg, args.name, args.models, args.sigmas, args.iterations, args.prompts
        )
        best = summary["best"]
        print(
            f"sweep best: sigma {best['sigma']:g}, iterations {best['iterations']}, "
            f"mean {best['mean_score']:.4f}"
        )
        return
    if args.command == "sweep-island":
        cfg = Config(
            seed=args.seed, device=args.device,
            evolution_iterations=args.iterations,
        )
        summary = sweep_island(
            cfg, args.name, args.models, args.islands, args.novelties,
            args.children, args.prompts,
        )
        best = summary["best"]
        print(
            f"island sweep best: islands {best['islands']}, "
            f"novelty {best['novelty']:g}, children {best['children']}, "
            f"mean {best['mean_score']:.4f}"
        )
        return
    if args.command == "kaggle-evolve":
        cfg = Config(seed=args.seed)
        record = run_kaggle_evolution(
            cfg, args.name, args.prompt, Path(args.out_dir),
            model_id=args.model, clip_id=args.clip,
            iterations=args.iterations, sigma=args.sigma, steps=args.steps,
            height=args.height, width=args.width, low_memory=args.low_memory,
            islands=args.islands, island_children=args.island_children,
            island_novelty=args.island_novelty,
            method=args.method, candidates=args.candidates,
            guidance_candidates=args.guidance_candidates,
            guidance_start=args.guidance_start,
            guidance_end=args.guidance_end,
        )
        print(
            f"{args.name}: CLIP score {record['score']:.4f}, "
            f"image {record['image']}"
        )
        return
    if args.command == "assemble-teacher":
        manifest = assemble_teacher(
            Path(args.downloads), Path(args.catalog), Path(args.out)
        )
        print(f"assembled {manifest['count']} teacher images into {args.out}")
        return
    if args.command == "ingest-teacher":
        manifest = ingest_teacher(Path(args.input), Path(args.out))
        print(f"indexed {manifest['count']} teacher images into {args.out}")
        return
    if args.command == "sana-check":
        result = check_sana_import()
        print(f"{result['class']} imports successfully")
        return

    cfg = Config(
        seed=args.seed,
        device=args.device,
        candidates=args.candidates,
        gate=args.gate,
        evolution_iterations=args.iterations,
        evolution_sigma=args.sigma,
        cma_dim=args.cma_dim,
        cma_population=args.cma_population,
        cma_generations=args.cma_generations,
        gradient_steps=args.gradient_steps,
        gradient_lr=args.gradient_lr,
        anneal_final=args.anneal_final,
        genetic_generations=args.genetic_generations,
        dps_lr=args.dps_lr,
        dps_candidates=args.dps_candidates,
        ensemble_critic_weight=args.ensemble_weight,
        memory_threshold=args.memory_threshold,
        guidance_scales=tuple(args.guidance_scales),
        guidance_candidates=args.guidance_candidates,
        guidance_start=args.guidance_start,
        guidance_end=args.guidance_end,
        guidance_step=args.guidance_step,
        rugged_variant=args.rugged_variant,
        rugged_ablate_count=args.rugged_ablate_count,
        rugged_ablate_deceptive=args.rugged_ablate_deceptive,
        rugged_ablate_noise=args.rugged_ablate_noise,
        save_images=args.save_images,
        learned_critic=args.learned_critic,
        rtpd_particles=args.rtpd_particles,
        rtpd_blocks=args.rtpd_blocks,
        rtpd_temperature=args.rtpd_temperature,
        rtpd_jitter=args.rtpd_jitter,
        rrd_particles=args.rrd_particles,
        rrd_blocks=args.rrd_blocks,
        rrd_threshold=args.rrd_threshold,
        rrd_jitter=args.rrd_jitter,
        rrd_rewind_alpha=args.rrd_alpha,
        rrd_late_start=args.rrd_late_start,
        crossover_elites=args.crossover_elites,
        crossover_final_fraction=args.crossover_final_fraction,
        crossover_sigma=args.crossover_sigma,
        island_count=args.island_count,
        island_elites=args.island_elites,
        island_novelty=args.island_novelty,
        island_children=args.island_children,
        island_sigma=args.island_sigma,
        fe_momentum=args.fe_momentum,
        fe_success_boost=args.fe_success_boost,
        fe_fail_shrink=args.fe_fail_shrink,
        fe_velocity_damp=args.fe_velocity_damp,
        verifier_mode=args.verifier,
    )
    record = evaluate(
        cfg, args.name, args.models, args.method, args.prompts,
        critic_name=args.critic,
    )
    print(
        f"{args.method}: mean score {record['mean_score']:.4f}, "
        f"exact match {record['exact_match_rate']:.2%} "
        f"({record['prompt_count']} held-out prompts)"
    )


if __name__ == "__main__":
    main()
