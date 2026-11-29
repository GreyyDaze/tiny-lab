"""Port of the winning local method (latent evolution) to SANA on Kaggle.

Heavy dependencies are imported lazily so the toy sandbox stays light.
Run with: python -m tinylab kaggle-evolve ...
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import torch

from .config import Config
from .logging_utils import write_result

DEFAULT_SANA_MODEL = "Efficient-Large-Model/Sana_1600M_1024px_diffusers"
DEFAULT_CLIP_MODEL = "openai/clip-vit-base-patch32"


def _require_kaggle_deps() -> None:
    try:
        import diffusers  # noqa: F401
        import transformers  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "Kaggle dependencies are missing. Install with: pip install -e '.[kaggle]'"
        ) from exc


def check_sana_import() -> dict[str, object]:
    """Verify the environment can import SanaPipeline without downloading weights."""
    try:
        from diffusers import SanaPipeline
    except Exception as exc:
        raise RuntimeError(
            "SanaPipeline import failed. On this Mac, rebuild pyenv Python "
            "with liblzma support (see docs/KAGGLE.md)."
        ) from exc
    return {"importable": True, "class": SanaPipeline.__name__}


def load_pipeline(model_id: str, device: str, low_memory: bool):
    """Load SANA with a T4-safe dtype policy."""
    _require_kaggle_deps()
    from diffusers import SanaPipeline

    pipe = SanaPipeline.from_pretrained(model_id, torch_dtype=torch.float32)
    pipe.transformer.to(torch.float16)
    pipe.text_encoder.to(torch.bfloat16)
    pipe.vae.to(torch.bfloat16)
    if low_memory:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def load_clip_scorer(model_id: str, device: str) -> Callable[[object, str], float]:
    """CLIP image-text similarity used as a verifier proxy on Kaggle."""
    _require_kaggle_deps()
    from transformers import CLIPModel, CLIPProcessor

    processor = CLIPProcessor.from_pretrained(model_id)
    model = CLIPModel.from_pretrained(model_id).to(device).eval()

    def score(image: object, prompt: str) -> float:
        inputs = processor(
            text=[prompt], images=image, return_tensors="pt",
            padding=True, truncation=True,
        )
        inputs = {key: value.to(device) for key, value in inputs.items()
                  if hasattr(value, "to")}
        with torch.inference_mode():
            logits = model(**inputs).logits_per_image
        return float(logits[0, 0].item())

    return score


def evolve_sana(pipe, scorer: Callable[[object, str], float], prompt: str, *,
                iterations: int, sigma: float, steps: int, seed: int,
                height: int, width: int, guidance_scale: float) -> dict[str, object]:
    """(1+1) evolution over SANA's initial latent, scored by CLIP."""
    if height % 32 or width % 32:
        raise ValueError("height and width must be divisible by 32")
    device = pipe._execution_device
    generator = torch.Generator(device="cpu").manual_seed(seed)
    latents = pipe.prepare_latents(
        1, pipe.transformer.config.in_channels, height, width,
        torch.float32, device, generator, None,
    )
    best_latents = latents.clone()
    best_score = float("-inf")
    best_image = None
    trace: list[dict[str, object]] = []

    for index in range(iterations + 1):
        result = pipe(
            prompt=prompt, latents=best_latents, num_inference_steps=steps,
            guidance_scale=guidance_scale, height=height, width=width,
            use_resolution_binning=False, output_type="pil",
        )
        image = result.images[0]
        score = scorer(image, prompt)
        trace.append({"step": index, "score": round(score, 4)})
        if score > best_score:
            best_score, best_image = score, image
        if index == iterations:
            break
        local_generator = torch.Generator(device="cpu").manual_seed(seed + 100 + index)
        noise = torch.randn(
            best_latents.shape, generator=local_generator, device="cpu"
        ).to(device=device, dtype=best_latents.dtype)
        best_latents = best_latents + sigma * noise

    if best_image is None:
        raise RuntimeError("Evolution produced no image")
    return {
        "image": best_image,
        "score": best_score,
        "trace": trace,
        "latents": best_latents,
    }


def best_of_n_sana(pipe, scorer: Callable[[object, str], float], prompt: str, *,
                   candidates: int, steps: int, seed: int,
                   height: int, width: int, guidance_scale: float) -> dict[str, object]:
    """Brute-force sampling: generate many independent images, keep the best."""
    device = pipe._execution_device
    best_image = None
    best_score = float("-inf")
    trace: list[dict[str, object]] = []
    for index in range(candidates):
        generator = torch.Generator(device="cpu").manual_seed(seed + index)
        latents = pipe.prepare_latents(
            1, pipe.transformer.config.in_channels, height, width,
            torch.float32, device, generator, None,
        )
        result = pipe(
            prompt=prompt, latents=latents, num_inference_steps=steps,
            guidance_scale=guidance_scale, height=height, width=width,
            use_resolution_binning=False, output_type="pil",
        )
        image = result.images[0]
        score = scorer(image, prompt)
        trace.append({"step": index, "score": round(score, 4)})
        if score > best_score:
            best_score, best_image = score, image
    if best_image is None:  # pragma: no cover
        raise RuntimeError("Best-of-N produced no image")
    return {"image": best_image, "score": best_score, "trace": trace}


def guidance_scale_sana(pipe, scorer: Callable[[object, str], float],
                        prompt: str, *, candidates: int, start: float,
                        end: float, steps: int, seed: int,
                        height: int, width: int) -> dict[str, object]:
    """Sweep guidance scale per prompt with a black-box verifier."""
    device = pipe._execution_device
    step = (end - start) / max(1, candidates - 1) if end > start else 0.05
    best_image = None
    best_score = float("-inf")
    trace: list[dict[str, object]] = []
    for index in range(candidates):
        scale = start + step * index
        generator = torch.Generator(device="cpu").manual_seed(seed + index)
        latents = pipe.prepare_latents(
            1, pipe.transformer.config.in_channels, height, width,
            torch.float32, device, generator, None,
        )
        result = pipe(
            prompt=prompt, latents=latents, num_inference_steps=steps,
            guidance_scale=scale, height=height, width=width,
            use_resolution_binning=False, output_type="pil",
        )
        image = result.images[0]
        score = scorer(image, prompt)
        trace.append({"step": index, "scale": round(scale, 3), "score": round(score, 4)})
        if score > best_score:
            best_score, best_image = score, image
    if best_image is None:  # pragma: no cover
        raise RuntimeError("Guidance sweep produced no image")
    return {"image": best_image, "score": best_score, "trace": trace}


def island_crossover_sana(pipe, scorer: Callable[[object, str], float],
                          prompt: str, *, iterations: int, sigma: float,
                          steps: int, seed: int, height: int, width: int,
                          guidance_scale: float, islands: int,
                          children: int, novelty: float) -> dict[str, object]:
    """Island model on SANA: independent chains, novelty-filtered crossover."""
    if islands < 2:
        raise ValueError("islands must be at least 2")
    best_image = None
    best_score = float("-inf")
    pool: list[tuple[float, object, object]] = []
    for island in range(islands):
        result = evolve_sana(
            pipe, scorer, prompt, iterations=iterations, sigma=sigma,
            steps=steps, seed=seed + island * 10_000, height=height,
            width=width, guidance_scale=guidance_scale,
        )
        if result["score"] > best_score:
            best_score, best_image = result["score"], result["image"]
        pool.append((result["score"], result["latents"], result["image"]))

    selected: list[tuple[float, object, object]] = []
    for candidate in sorted(pool, key=lambda item: item[0], reverse=True):
        if all(
            float(torch.nn.functional.cosine_similarity(
                candidate[1].flatten(), kept[1].flatten(), dim=0
            )) < novelty
            for kept in selected
        ):
            selected.append(candidate)

    trace: list[dict[str, object]] = []
    for index in range(children):
        generator = torch.Generator(device="cpu").manual_seed(seed + 2000 + index)
        pair = torch.multinomial(
            torch.ones(len(selected)), 2, replacement=False, generator=generator
        )
        first, second = selected[int(pair[0])], selected[int(pair[1])]
        alpha = float(torch.rand(1, generator=generator).item())
        noise = torch.randn(
            first[1].shape, generator=generator, device="cpu"
        ).to(device=first[1].device, dtype=first[1].dtype)
        child = alpha * first[1] + (1.0 - alpha) * second[1] + sigma * noise
        result = pipe(
            prompt=prompt, latents=child, num_inference_steps=steps,
            guidance_scale=guidance_scale, height=height, width=width,
            use_resolution_binning=False, output_type="pil",
        )
        image = result.images[0]
        score = scorer(image, prompt)
        trace.append({"step": index, "score": round(score, 4)})
        if score > best_score:
            best_score, best_image = score, image
    if best_image is None:  # pragma: no cover
        raise RuntimeError("Island crossover produced no image")
    return {"image": best_image, "score": best_score, "trace": trace}


def run_kaggle_evolution(cfg: Config, name: str, prompt: str, out_dir: Path, *,
                         model_id: str = DEFAULT_SANA_MODEL,
                         clip_id: str = DEFAULT_CLIP_MODEL,
                         iterations: int, sigma: float, steps: int,
                         height: int, width: int, low_memory: bool,
                         islands: int = 1, island_children: int = 8,
                         island_novelty: float = 0.9,
                         method: str = "evolution",
                         candidates: int = 179,
                         guidance_candidates: int = 179,
                         guidance_start: float = 4.0,
                         guidance_end: float = 8.0) -> dict[str, object]:
    """Full Kaggle run: load models, evolve, save image and structured result."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda":
        raise RuntimeError("Kaggle evolution requires a CUDA GPU")
    out_dir.mkdir(parents=True, exist_ok=True)
    pipe = load_pipeline(model_id, device, low_memory)
    scorer = load_clip_scorer(clip_id, device)
    if method == "guidance-scale":
        result = guidance_scale_sana(
            pipe, scorer, prompt, candidates=guidance_candidates,
            start=guidance_start, end=guidance_end, steps=steps,
            seed=cfg.seed, height=height, width=width,
        )
        method_name = "guidance-scale"
    elif method == "best-of-n":
        result = best_of_n_sana(
            pipe, scorer, prompt, candidates=candidates, steps=steps,
            seed=cfg.seed, height=height, width=width, guidance_scale=4.5,
        )
        method_name = "best-of-n"
    elif islands > 1:
        result = island_crossover_sana(
            pipe, scorer, prompt, iterations=iterations, sigma=sigma,
            steps=steps, seed=cfg.seed, height=height, width=width,
            guidance_scale=4.5, islands=islands, children=island_children,
            novelty=island_novelty,
        )
        method_name = "island-crossover"
    else:
        result = evolve_sana(
            pipe, scorer, prompt, iterations=iterations, sigma=sigma,
            steps=steps, seed=cfg.seed, height=height, width=width,
            guidance_scale=4.5,
        )
        method_name = "evolution"
    image_path = out_dir / f"{name}.png"
    result["image"].save(image_path)
    record = {
        "kind": "kaggle-evolve",
        "name": name,
        "method": method_name,
        "prompt": prompt,
        "config": cfg.to_dict(),
        "sana_model": model_id,
        "critic": clip_id,
        "image": str(image_path),
        "score": round(float(result["score"]), 4),
        "trace": result["trace"],
    }
    write_result(cfg.with_overrides(runs_dir=out_dir / "runs"), name, record)
    return record
