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

## Phase C — new search methods (all on 16 prompts, oracle score)

| Method | Samples | Mean score | Exact match |
|---|---|---|---|
| evolution, sigma 1.5, 16 iters | 17 | 0.7200 | 0% |
| **evolution, sigma 1.5, 32 iters** | **33** | **0.7482** | **18.75%** |
| CMA-ES with learned critic (dim 24, 2 gens) | 17 | 0.6277 | 0% |
| CMA-ES with verifier (dim 24, 2 gens) | 17 | 0.7007 | 6.25% |
| CMA-ES with verifier (dim 48, 2 gens) | 17 | 0.6983 | 0% |
| CMA-ES with verifier (dim 12, 4 gens) | 33 | 0.7368 | 18.75% |
| CMA-ES with verifier (dim 24, 4 gens) | 33 | 0.7412 | 25.00% |
| gradient-guided refinement (6/12/10 steps) | — | 0.6403 / 0.6488 / 0.6468 | 0% |
| annealed evolution, 32 iters, final sigma 0.3 | 33 | 0.7347 | 12.50% |

### Interpretation

- **The learned critic fails as a search signal** (0.6277): it reaches 92% pair
  accuracy but does not align with the oracle, so optimizing it moves away from
  the real objective. Reward mismatch, not a bad optimizer.
- **CMA-ES with the verifier is close but not better** at equal sample budget.
  With a larger budget it reaches 0.7412, still below plain evolution's 0.7482.
- **Gradient ascent through the stochastic sampler is unstable** and clearly
  worse (≈0.64) across three learning rates.
- **Annealing the step size does not help** (0.7347 vs 0.7482).
- **Winner:** simple (1+1) evolution with a larger iteration budget. More search
  compute beats cleverer optimizers at this scale.

## What moves to Kaggle

**Latent evolution with sigma 1.5 and 32 iterations**, using SANA-1.5 1.6B and
a CLIP verifier proxy. Implementation: `src/tinylab/kaggle.py`. CMA-ES, the
learned critic, gradient refinement and annealing are retained as validated
negative results.
