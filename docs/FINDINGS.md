# Findings so far

## Phase A — no-training methods

Setup: toy conditional diffusion, 32px synthetic shapes, 8 held-out prompts,
toy oracle verifier. Results are in `runs/*/result.json` (gitignored); numbers
are copied here for the record.

### Pass 1 — 200-step base model

| Method | Mean score | Exact match |
|---|---|---|
| baseline | 0.5383 | 0% |
| best-of-8 | **0.5875** | 0% |
| evolution (6 iters) | 0.5672 | 0% |
| ensemble (two seeds, gate 0.5) | 0.5299 | 0% |

### Pass 2 — 800-step base model

| Method | Mean score | Delta vs baseline | Samples used |
|---|---|---|---|
| baseline | 0.6083 | — | 1 |
| best-of-8 | 0.6663 | +9.5% | 8 |
| best-of-16 | 0.6699 | +10.1% | 16 |
| evolution (6 iters) | 0.6510 | +7.0% | 7 |
| evolution (12 iters) | **0.6755** | **+11.0%** | 13 |
| ensemble (two seeds, gate 0.5) | 0.6293 | +3.5% | 1 |

### Interpretation

- **Evolution with 12 iterations is the winner** (+11.0%), and it uses 13
  generated samples versus 16 for best-of-16. At comparable inference cost,
  guided search beats brute-force candidate sampling.
- **Best-of-N is the reliable second** (+9.5% at 8 candidates), with a flat
  return past 8 candidates (+10.1% at 16) — poor scaling for brute force.
- **Evolution scales with iterations** (+7.0% at 6 → +11.0% at 12). This is the
  most promising result to take to Kaggle.
- **Naive ensemble is base-quality dependent**: it hurt with 200-step models
  (-1.6%) but helped with 800-step models (+3.5%). Keep it as a secondary lead;
  a learned gate or shared initialization may make it robust.
- **Exact-match remains 0%** even at 800 steps. These numbers validate
  *relative method gains*, not final image quality.

### Phase A conclusion

Carry **latent evolution** forward as the primary method to port to Kaggle,
with best-of-N as a close second. Next local work: tune evolution's mutation
sigma and iteration count, then start Phase B (latent programs and
per-prompt hypernetwork) on the same harness.
