# Findings

## Phase A — no-training methods

Setup: toy conditional diffusion, 32px synthetic shapes, toy oracle verifier.
Results are in `runs/*/result.json` (gitignored); numbers are copied here.

### Pass 1 — 200-step base model (8 held-out prompts)

| Method | Mean score |
|---|---|
| baseline | 0.5383 |
| best-of-8 | 0.5875 |
| evolution (6 iters) | 0.5672 |
| ensemble (two seeds, gate 0.5) | 0.5299 |

### Pass 2 — 800-step base model (8 held-out prompts)

| Method | Mean score | Delta vs baseline |
|---|---|---|
| baseline | 0.6083 | — |
| best-of-8 | 0.6663 | +9.5% |
| best-of-16 | 0.6699 | +10.1% |
| evolution (6 iters) | 0.6510 | +7.0% |
| evolution (12 iters) | 0.6755 | +11.0% |
| ensemble (two seeds, gate 0.5) | 0.6293 | +3.5% |

Evolution beat brute-force sampling at comparable cost (13 samples vs 16).

## Evolution tuning

First sweep (8 prompts, 800-step base): sigmas 0.25/0.5/0.75/1.0 ×
iterations 8/12/16. Best: **sigma 1.0, 16 iters → 0.7140**.

Because the best sigma sat at the sweep boundary, a wider sweep ran on 16
prompts:

| Sigma (16 iters) | Mean score |
|---|---|
| 1.0 | 0.7011 |
| **1.5** | **0.7200** |
| 2.0 | 0.7196 |

**Selected setting: sigma 1.5, 16 iterations** (17 generated samples per
prompt). This is the method and configuration ported to Kaggle.

## Phase B — structured programs and per-prompt hypernetworks

| Model / method | Prompts | Mean score | Exact match |
|---|---|---|---|
| base, baseline | 8 | 0.6083 | 0% |
| program, program | 8 | 0.6083 | 0% |
| hyper, hyper | 8 | 0.6138 | 0% |
| base + tuned evolution | 8 | 0.7140 | 0% |
| program + tuned evolution | 8 | 0.7081 | 0% |
| hyper + tuned evolution | 8 | 0.7066 | 12.5% |
| base + tuned evolution | 16 | 0.7011 | 6.25% |
| hyper + tuned evolution | 16 | 0.6978 | 6.25% |

### Interpretation

- Both Phase B mechanisms were implemented and trained successfully.
- Neither beats the strong baseline reliably. The small differences are within
  noise at this scale; the 12.5% exact-match result did not reproduce on 16
  prompts.
- **Decision:** keep the code as validated ablations, but do not carry Phase B
  into the Kaggle port. Structured conditioning needs a stronger verifier or a
  larger base before it can show a real gain here.

## What moves to Kaggle

Latent evolution with sigma 1.5 and 16 iterations, using SANA-1.5 1.6B and a
CLIP verifier proxy. Implementation: `src/tinylab/kaggle.py`.
