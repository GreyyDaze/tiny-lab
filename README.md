# tiny-lab

Toy-scale research sandbox for the plan in [`prd.md`](prd.md). The goal is to
prove generation *methods* on an Apple M1 before spending Kaggle GPU hours.

The first experiments are Phase A: best-of-N, collaborative decoding and latent
evolution on a tiny conditional diffusion model trained on synthetic shapes.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

On this Mac, Torch already works with MPS. `torchvision` is not used and not
required — the sandbox generates its own data.

## Usage

```bash
# Train two small models with different seeds (for collaborative decoding).
tinylab train --name base --seed 7 --steps 200
tinylab train --name alt --seed 8 --steps 200

# Phase B model kinds: structured programs and per-prompt hypernetworks.
tinylab train --name program --model-kind program --steps 200
tinylab train --name hyper --model-kind hyper --steps 200

# Compare methods on held-out prompts.
tinylab eval --name baseline --models base --method baseline
tinylab eval --name best-of-8 --models base --method best-of-n --candidates 8
tinylab eval --name collab --models base alt --method ensemble --gate 0.5
tinylab eval --name evolve --models base --method evolution --iterations 16 --sigma 1.0
tinylab eval --name program --models program --method program
tinylab eval --name hyper --models hyper --method hyper

# Phase C: alternative search methods (all negative results locally).
tinylab train-critic --name toy-critic --steps 2000
tinylab eval --name cma --models base800 --method cma-search --prompts 16
tinylab eval --name cma-critic --models base800 --method cma-evolution \
  --critic toy-critic --prompts 16
tinylab eval --name grad --models base800 --method gradient --prompts 16
tinylab eval --name anneal --models base800 --method annealed-evolution \
  --iterations 32 --prompts 16

# RRD: trajectory rewind variants (Reward-Rewound Diffusion).
tinylab eval --name rrd --models base800 --method rrd --prompts 16
tinylab eval --name rrd-anchor --models base800 --method rrd-anchor \
  --iterations 56 --sigma 1.5 --rrd-threshold 0.01 --rrd-jitter 0.05 --prompts 16

# Hard mode winner: guidance-scale sweep (rugged verifier, 179 scales).
tinylab eval --name hard-guidance --models base800 --method guidance \
  --verifier rugged --guidance-candidates 179 --guidance-start 4.0 \
  --guidance-end 8.0 --prompts 16

# Hard mode: evolution alone is much weaker (0.4921 vs 0.6965).
tinylab eval --name rugged-evolve --models base800 --method evolution \
  --verifier rugged --iterations 178 --sigma 1.5 --prompts 16

# Best method at equal budget on smooth mode: plain evolution → 0.8614.
tinylab eval --name best --models base800 --method evolution \
  --iterations 178 --sigma 1.5 --prompts 16

# Tune evolution, then compare every recorded evaluation.
tinylab sweep --name evolve-tuning --models base \
  --sigmas 0.25 0.5 0.75 1.0 --iterations 8 12 16
tinylab report

# Save arena downloads as images/<model>/pNN__<n>.png, then assemble once.
python -m tinylab assemble-teacher --downloads images --out data/teacher

# Verify SANA imports locally, then port the winning method on Kaggle
# (see docs/KAGGLE.md for the lzma fix and GPU requirements).
python -m tinylab sana-check
python -m tinylab kaggle-evolve --name run1 --prompt "..." --low-memory
```

Every command writes a JSON result to `runs/<name>/result.json` and a summary
to stdout. `runs/` and `data/` are gitignored. Initial findings are recorded in
[`docs/FINDINGS.md`](docs/FINDINGS.md).

## Tests

```bash
python -m unittest discover -s tests -v
```

## Guides

- [`docs/EXPLAINER.md`](docs/EXPLAINER.md) — plain-language roadmap from the basics
- [`prd.md`](prd.md) — the full plan
- [`docs/FINDINGS.md`](docs/FINDINGS.md) — experimental results
- [`docs/TEACHER_DATA.md`](docs/TEACHER_DATA.md) — arena downloads: how many, which models, hard prompts
- [`docs/PRIOR_ART.md`](docs/PRIOR_ART.md) — literature check on the island variant
- [`docs/KAGGLE.md`](docs/KAGGLE.md) — Kaggle GPU run and local lzma fix

See [`AGENTS.md`](AGENTS.md) for the rules that govern this repo.
