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

## Phase D — remaining candidate methods (16 prompts, oracle score)

| Method | Samples | Mean score | Exact match |
|---|---|---|---|
| genetic crossover (8 pop, 4 gens) | 32 | 0.7226 | 0% |
| genetic crossover (8 pop, 8 gens) | 56 | 0.7722 | 31.25% |
| guidance-scale search (6 scales) | 6 | 0.6802 | 6.25% |
| latent memory bank (32 iters) | 33 | 0.7029 | 6.25% |
| DPS-style step guidance (4 candidates) | 4 | 0.6419 | 0% |
| multi-critic ensemble CMA (4 gens) | 33 | 0.5207 | 0% |
| **evolution, sigma 1.5, 56 iters** | **57** | **0.7810** | **25.00%** |

### Interpretation

- **Genetic crossover is the best of the new methods** (0.7722 with a larger
  budget) but still loses to plain evolution at the same budget (0.7810).
- **Guidance-scale search, memory bank, DPS and multi-critic ensemble all
  fail** to beat the baseline. The multi-critic version is the worst — adding
  the learned critic again injects reward mismatch.
- **Conclusion unchanged:** at this scale, more inference search with the
  direct verifier beats smarter optimizers and learned surrogates.

## RTPD — Reward-Tilted Particle Diffusion (our own name)

Invented as a new algorithm, not just a setting: keep 8–32 noisy particles,
denoise them in blocks, score a predicted clean image at each block, resample
good particles with softmax weights + jitter, and continue. It uses a
black-box verifier during generation, unlike evolution/CMA which only score
the final image. No gradients are required.

| Configuration | Particles | Blocks | Mean score |
|---|---|---|---|
| default | 8 | 4 | 0.6727 |
| tuned | 32 | 4 | 0.7052 |
| late resampling | 32 | 2 | 0.6896 |

**RTPD fails** to beat plain evolution (0.7810). Intermediate verifier scores
do not predict final quality well enough, so resampling steers particles the
wrong way. Retained as a documented negative result. The name RTPD is our own
label, not a published algorithm name.

## RRD — Reward-Rewound Diffusion (our own name)

Backtracking search over denoising paths. Each trajectory remembers its own
best latent; if its score drops, it rewinds to that snapshot instead of dying.
Three variants plus an "anchor" version applied to the winning evolution
algorithm were tested on 16 prompts.

| Method | Setting | Mean score | Exact match |
|---|---|---|---|
| rrd (base) | 8 particles, 4 blocks, threshold 0.05 | 0.6694 | 0% |
| rrd-v2 | + resampling + elitism | 0.6769 | 0% |
| rrd-v3 | + soft rewind | 0.6769 | 0% |
| rrd-anchor | threshold 0.05, jitter 0.3 | 0.7502 | 25% |
| rrd-anchor-soft | alpha 0.7 | 0.7307 | 18.75% |
| rrd-anchor | threshold 0.02, jitter 0.1 | 0.7612 | 12.5% |
| **rrd-anchor** | **threshold 0.01, jitter 0.05** | **0.7808** | 18.75% |
| rrd-anchor | threshold 0.1, jitter 0.5 | 0.7098 | 12.5% |
| rrd-anchor | threshold 0.005, jitter 0.02 | 0.7769 | 37.5% |
| rrd-anchor | threshold 0.015, jitter 0.03 | 0.7768 | 18.75% |

### Interpretation

- Full RRD rewinding fails (≈0.67): intermediate scores are poor predictors.
- Moving the rewind idea onto the winning evolution algorithm works much
  better. The best tuning reaches **0.7808**, only 0.0002 below plain
  evolution's **0.7810** — a statistical tie, not a win.
- Some anchor settings produce the highest exact-match rate seen (37.5%) but
  a lower mean score, so they are not adopted.
- **Decision:** keep RRD as a documented near-tie; Kaggle still uses plain
  evolution. The name RRD is our own label, not a published algorithm name.

## Late-stage elite crossover

Run stable final-score evolution for most of the budget, save the top latents,
then mix them only in the last fraction of steps. Only final images are scored.

| Setting | Mean score | Exact match |
|---|---|---|
| elites 3, final 20%, sigma 0.6 | 0.7727 | 12.5% |
| elites 3, final 10%, sigma 0.6 | **0.7738** | 18.75% |
| elites 5, final 30%, sigma 0.3 | 0.7706 | 18.75% |
| elites 3, final 20%, sigma 0.3 | 0.7703 | 12.5% |

Best result 0.7738, below plain evolution's 0.7810. The idea is sound but
mixing elites cannot beat simply continuing stable hill-climbing. Retained as
a negative result.

## Island crossover — NEW WINNER

Three independent evolution chains with different seeds produce elites from
different regions. A novelty filter removes near-duplicate latents, then
crossover children between islands are added as **extra** samples. The
best-so-far is always kept, so extra samples cannot hurt.

| Method | Seed | Mean score | Exact match |
|---|---|---|---|
| evolution, 56 iters | 7 | 0.7810 | 25.00% |
| island crossover, 3 islands | 7 | **0.8384** | **81.25%** |
| evolution, 56 iters | 11 | 0.7897 | 25.00% |
| island crossover, 3 islands | 11 | **0.8383** | **81.25%** |

The win reproduces on a different prompt set and is large (+0.05 mean,
+56 points exact match). Island crossover is now the shipped algorithm.

## Feedback Evolution (FE)

Adaptive proposal distribution: keep a velocity vector and a step size; grow
both after an improvement, shrink them after a failure. Same 179-generation
budget as fair-budget evolution.

| Seed | FE | Plain evolution |
|---|---|---|
| 7 | 0.7158 | **0.8614** |
| 11 | 0.7284 | **0.8634** |

FE fails clearly on both seeds. Feedback on a smooth toy landscape is noisier
than useful; fixed-sigma hill-climbing remains stronger.

## Hard mode (rugged verifier)

Added a rugged verifier: non-linear color-distance penalties, a deceptive band
where nearly-correct images are punished, object-count penalties, outside-region
variance, deterministic label noise. First version was too destructive (scores
near 0); retuned to multiplicative penalties so generated images score 0.4–0.6.

Same 179-generation budget, 16 prompts, seed 7:

| Method | Mean score |
|---|---|
| **guidance-scale search (179 scales)** | **0.6965** |
| RRD-v2 / RRD-v3 (179 particles) | 0.6646 |
| RTPD (179 particles) | 0.6603 |
| RRD base (179 particles) | 0.6388 |
| best-of-N (179 candidates) | 0.6327 |
| DPS-style guidance | 0.6319 |
| genetic crossover | 0.6136 |
| CMA-ES | 0.5868 |
| memory bank | 0.5874 |
| late-stage elite crossover | 0.5855 |
| island crossover | 0.5764 |
| feedback evolution | 0.5665 |
| multi-critic ensemble CMA | 0.5043 |
| RRD anchor / soft | 0.4959 / 0.4837 |
| plain evolution | 0.4921 |

Seed 11 (same settings):

| Method | Mean score |
|---|---|
| **best-of-N** | **0.6288** |
| CMA-ES | 0.5849 |
| feedback evolution | 0.5845 |
| island crossover | 0.5806 |
| plain evolution | 0.5042 |
| **guidance-scale search (seed 11)** | **0.6766** |

### Controls against verifier artifacts

| Control | Result | Meaning |
|---|---|---|
| Random verifier, 179 candidates | guidance 0.9943, best-of-N 0.9932 | Both just take the max of 179 random draws — high score here means nothing |
| Ablate count penalty | guidance 0.7544 vs best-of-N 0.6657 | Guidance still leads |
| Ablate deceptive band | guidance 0.7705 vs best-of-N 0.6660 | Guidance still leads |
| Ablate label noise | guidance 0.7263 vs best-of-N 0.6127 | Guidance still leads |
| Cross-transfer to rugged variant 2 | guidance images 0.6141 vs best-of-N 0.5659 | Guidance images transfer |
| Cross-transfer to smooth oracle | guidance images 0.8073 vs best-of-N 0.6682 | Guidance images are genuinely better |
| Artifact inspection | guidance 1.19 regions vs best-of-N 1.75 | No obvious exploit; expected count is ~2 |
| Learned CNN critic, 2 seeds | guidance 0.6101 / 0.6103 vs best-of-N 0.6164 / 0.6167 | Best-of-N wins this verifier family |
| Rugged variant 2, 2 seeds | guidance 0.6578 / 0.6336 vs best-of-N 0.6232 / 0.6078 | Guidance still wins |
| New prompt set (seed 13) | guidance 0.7317 vs best-of-N 0.6327 | Guidance still wins |
| Variant-2 rivals (seed 7) | RRD-v2 0.6390, RTPD 0.6292, genetic 0.5836, evolution 0.4353 | All below guidance 0.6578 |
| Smooth mode, 179 scales | guidance 0.8285 / 0.8028 (seeds 7/11) | Below fair-budget evolution 0.8614 / 0.8634 |

The learned-critic reversal is stable across seeds: guidance's advantage is
strong for hand-written rugged verifiers and transfers to the smooth oracle,
but it does not hold for the learned CNN verifier family. The honest result
is that the best method depends on the verifier family, so the real SANA run
must test evolution and guidance-scale with its actual CLIP/VLM verifier.

### Confirmation checks for guidance-scale search

1. **New seed:** guidance 0.6766 beats best-of-N 0.6305, RTPD 0.6472,
   RRD-v2/v3 0.6511, genetic 0.6069, evolution 0.5042.
2. **Closest rivals on seed 11:** all below guidance (above).
3. **Not a grid artifact:** default 1.0–9.95 grid 0.6965; wide 0.5–15.0 grid
   0.7061; focused 4.0–8.0 grid **0.7325**. A focused range is better.
4. **Not verifier-specific:** rugged variant 2 gives guidance 0.6578 vs
   best-of-N 0.6232.

Guidance-scale search is the robust hard-mode winner. The win is about the
landscape, not one seed, one grid, or one hand-written verifier.

The ranking reverses completely on the rugged landscape. Guidance-scale
search wins by sweeping how strongly the prompt steers generation; particle
resampling (RTPD/RRD) and broad sampling (best-of-N) also beat greedy
evolution, which is last. This confirms that the smooth toy landscape favored
a single method and that verifier shape changes the winner.

Additional hard-mode result (same budget): **RTPD with 179 particles scores
0.6603**, beating best-of-N's 0.6327. So intermediate resampling can help on a
rugged verifier even though it failed on the smooth one. Remaining methods are
being run one at a time.

Method choice depends on verifier landscape: evolution wins on smooth/aligned
verifiers; broad sampling and particle resampling win on rugged/noisy ones.
Both must be tested on SANA before choosing the Kaggle default.

## Final robustness verdict

- Two extra seeds (8, 9) confirm island crossover is stable (0.8381 / 0.8363),
  but **fair-budget evolution wins**: 0.8614 / 0.8634 with the same ~179
  generations. The earlier island win came from ~3x more compute.
- Worst-case check: no collapses; island minimum 0.745, fair-evolution minimum
  0.778 over 16 prompts.
- Sensitivity sweep (islands 2/4, novelty 0.8/0.95, children 4/16, 56 iters):
  best 0.7753, below the default island setting and well below fair-budget
  evolution. Settings matter sharply; no grid variant wins.
- **Shipped algorithm: plain evolution, sigma 1.5, 178 iterations (179
  generations).** Island crossover and FE are retained as documented negative
  results.

## What moves to Kaggle

**Plain evolution with sigma 1.5 and 178 iterations**, using SANA-1.5 1.6B and
a CLIP verifier proxy. Implementation: `src/tinylab/kaggle.py`. All other
methods are retained as validated negative results.
