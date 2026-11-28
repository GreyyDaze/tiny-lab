# tiny-lab rules

This repo validates image-generation *methods* at toy scale before they are
scaled on Kaggle. Rules are deliberately small and strict.

## Layout

- `src/tinylab/` — all implementation. No scripts at repo root except the
  package entry point.
- `tests/` — pure-logic unit tests; no downloads, no network.
- `data/` and `runs/` — generated artifacts, gitignored. Never commit them.
- `prd.md` — the plan. Update it when the plan changes, not when code changes.

## Code rules

- One public entry point: `python -m tinylab`. CLI only parses and dispatches.
- A function lives in exactly one module. Import shared helpers; never copy them.
- `pyproject.toml` is the only dependency source. No `requirements.txt`.
- All tunable values live in `config.py`; no magic numbers in method bodies.
- Every run is reproducible: explicit seed, resolved device, JSON result file.
- Results are written atomically (temp file + `os.replace`).
- Fail with clear errors; log context before raising. No silent fallbacks.
- Deterministic tests. MPS if available, otherwise CPU. No model downloads.

## Research rules

- A method counts only if it beats the baseline on held-out prompts.
- Every experiment logs metrics as JSON, including the exact config and seed.
- The toy verifier is an oracle/proxy, not a learned critic. Label it as such.
- No capability claim without a number attached.
