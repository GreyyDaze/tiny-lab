# Final plan — small general image model, built and owned by us

## 0. What we're building

A **small, general text-to-image model** (≈1–2B parameters, a few GB) that handles everyday prompts, then ships inside `visionlab` so any person gets:

> one Generate button → live plain-English progress → downloadable image/video → saved history

The user never sees model choices, Kaggle, or settings. That is non-negotiable (visionlab AGENTS.md rule 0).

**Honest target:** "good at most things, small, fast, ours." Not Google/GPT parity on text rendering, 10-reference editing, or native 2K — those are the three gaps we attack separately.

## 1. Constraints we work inside

- **Mac:** Apple M1, **8 GB unified memory**, 8 cores. Good for toy-scale method research and quantized inference; not for training a 1.6B model.
- **Kaggle free:** 2× T4 (16 GB each), ~29 GB RAM, ~30 GPU-hours/week, 12-hour sessions, 20 GB saved disk. Model weights go to HF Hub / scratch, not `/kaggle/working`.
- **Implementation starts with the Mac sandbox only.** Kaggle work begins after a method wins locally.

## 2. Immediate operational fixes for visionlab (independent of research)

- Gate attention slicing / VAE tiling behind low-memory mode instead of always on (`core/generator.py`).
- Share img2img weights via `from_pipe` instead of loading a second SDXL.
- Run the critic in fp16/bf16 **only when it is GPU-resident**; CPU path stays fp32.
- Batch VLM candidate scoring; parallelize thumbnail downloads.
- Add x264 `-preset veryfast` and reduce ffmpeg 2× supersampling.
- `job_workers=2` must be pinned to separate GPUs or serialized — current code doesn't use both T4s.
- Docs: fix PixArt size (~22 GB of files, not 3 GB) and remove P100 from `docs/KAGGLE.md` (retired Sep 2026).

## 3. Mac phase — `tiny-lab` (this project)

Purpose: **prove mechanisms cheaply before spending Kaggle hours.**

- New repo, own venv, toy data: CIFAR-10 / MNIST / 64px FFHQ, models ~5–20M params.
- One entry point, deterministic seeds, JSON logs, no committed artifacts.
- Metrics from day one: CLIP score, composition accuracy on synthetic box prompts, character accuracy, preserve/edit accuracy.

### Experiments, in order

**A. No-training experiments**
1. Best-of-N with a verifier (baseline we already have in `evolve`).
2. Collaborative decoding — blend two small diffusion models with a learned gate.
3. Latent evolution — CMA-ES over initial noise with a VLM reward.
4. Keep only what beats baseline on held-out prompts.

**B. Toy-training experiments**
5. Latent image programs — objects + relations + boxes as tokens, not free text.
6. Per-prompt hypernetwork — tiny network predicts LoRA weights from the prompt.
7. Retrieval-conditioned generation — CLIP-kNN anchors.
8. Region-level reward / DPO — dense signal instead of one global score.

**C. The three capability prototypes (still toy scale)**
9. **Typography module:** glyph tokens with character positions + OCR reward → perfect text.
10. **Object-token editor:** references become identity tokens; edit instruction becomes a select→operate→preserve program with a consistency loss → multi-image editing.
11. **Cascaded refiner:** small semantic model → small detail model, plus a depth/normal/light prior and adversarial + perceptual losses → photorealism.

These three modules plus a router = the "universal token interface": convert words, glyphs, object identities, edit operations and layouts into one compact program that a small decoder executes.

## 4. Kaggle phase — scale the winners

**Base:** SANA-1.5 1.6B — general-purpose, Apache-2.0, ~5 GB in bf16, native 1024px, full training code. Teacher outputs from Seedream/GPT/Google are approved as distillation targets; use only images generated under our own authorized accounts, each paired with its exact prompt and source model name.

**Data:** 200k → 1M broad image-caption pairs (DataComp/LAION/CC12M/OpenImages + public Kaggle datasets). Recaption with Qwen2.5-VL into dense consistent prompts; CLIP/aesthetic filter; perceptual-hash dedupe; safety filter. Store curated subset as HF/Kaggle Dataset.

**Training:** 256px, bf16, gradient checkpointing, 8-bit AdamW; one T4 trains, the other captions/evaluates via `CUDA_VISIBLE_DEVICES`; checkpoints to HF every N steps so 12-hour session limits are safe.

**Tracks:**
- **Fast:** continue-train SANA-1.6B on the broad data + winning method → usable general model in days-to-a-week.
- **Real experiment:** train SANA-0.6B from scratch → genuinely our weights, ~2–6 weeks of weekly quota.

**Then:** high-res finetune at 512/768; SANA-Sprint consistency distillation to 1–4 steps; optional generic Real-ESRGAN upscaler.

**Evaluation:** GenEval, DPG-Bench, T2I-CompBench, COCO CLIP/FID, plus VLM preference. Every experiment is an ablation against the fixed SANA baseline, logged as JSON.

## 5. Product integration in `visionlab` (only after a method wins)

Additive changes inside existing boundaries:

- `core/config.py` — SANA registry entries, model IDs, steps, size.
- `core/generator.py` — SANA loader + generate function, sharing the cached pipeline.
- New small primitives in `core/` — planner, glyph conditioner, editor, refiner, router.
- `pipelines/evolve.py` or new `pipelines/research.py` — orchestration with structured JSON results.
- `cli/main.py` — research/dev flags only; dispatch, no business logic.
- `pyproject.toml` — only if training needs a new package (e.g. `bitsandbytes`).
- Tests in `tests/unit/`; opt-in integration for models.

**No changes:** web UI, server job model, Postgres history, security/media primitives, chain resume. Model/speed choices stay hidden from users. If a capability still fails, the app falls back to an API for that case — transparently to the user.

## 6. Hosting (secondary)

Kaggle is primary for GPU work. Lightning AI or Modal is the fallback when a persistent, legitimate API server is needed (Colab free explicitly restricts that; HF ZeroGPU is demo-only at 5 min/day).

## 7. Milestones and exit criteria

| Phase | Exit criterion |
|---|---|
| Operational fixes | Faster runs, no double SDXL load, docs corrected |
| Mac A | At least one no-training method beats baseline on held-out prompts |
| Mac B/C | Mechanisms validated; typography and edit prototypes show measurable gains |
| Kaggle data | 200k+ clean recaptioned pairs published |
| Kaggle fast track | SANA + winning method beats baseline on GenEval/DPG |
| From-scratch | Our own 0.6B weights, evaluated |
| Product | One Generate button, progress, download, history — with the new model behind it |

## 8. What "done" means

Not "we cloned Seedream." Done means: **a small general model we own, produced by a method we validated, running on our Mac and inside visionlab, good at most everyday prompts** — with the three hard gaps attacked by separate modules rather than pretending one small network can do everything.

Inshallah — we test cheaply, measure honestly, keep only what works, then scale. That's the whole plan.
