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

# Compare methods on held-out prompts.
tinylab eval --name baseline --models base --method baseline
tinylab eval --name best-of-8 --models base --method best-of-n --candidates 8
tinylab eval --name collab --models base alt --method ensemble --gate 0.5
tinylab eval --name evolve --models base --method evolution --iterations 6

# Compare every recorded evaluation
tinylab report
```

Every command writes a JSON result to `runs/<name>/result.json` and a summary
to stdout. `runs/` and `data/` are gitignored. Initial findings are recorded in
[`docs/FINDINGS.md`](docs/FINDINGS.md).

## Tests

```bash
python -m unittest discover -s tests -v
```

See [`AGENTS.md`](AGENTS.md) for the rules that govern this repo.
