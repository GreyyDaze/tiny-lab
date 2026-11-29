# Kaggle port

A ready-to-run notebook is at [`deploy/kaggle_evolution.ipynb`](../deploy/kaggle_evolution.ipynb).
Upload it to Kaggle, set **GPU T4 x2** and Internet **On**, and run all cells.

The locally validated winner — **latent evolution over the initial noise** — is
ported to SANA in `src/tinylab/kaggle.py`. It uses CLIP similarity as a verifier
proxy; a VLM critic can replace `load_clip_scorer` later.

## Prerequisites (need your input)

1. A Kaggle notebook with **GPU T4 ×2** and internet enabled.
2. `pip install -e '.[kaggle]'` inside that notebook.
3. Optional: Hugging Face token if you want to publish checkpoints/results.
4. **Approved:** outputs from Seedream / GPT / Google image models may be used
   as distillation data. We will only use images generated under your own
   authorized accounts and keep each image paired with its prompt. Scraped
   third-party images remain excluded.

I cannot start or run a Kaggle session from this Mac — you will need to create
the notebook and run the command below.

## Command

```python
!git clone https://github.com/GreyyDaze/tiny-lab.git /kaggle/working/tiny-lab
%cd /kaggle/working/tiny-lab
!pip install -e '.[kaggle]'

!python -m tinylab kaggle-evolve \
    --name first-sana-run \
    --prompt "a ceramic mug on marble, soft studio light" \
    --out-dir /kaggle/working/data \
    --method guidance-scale --guidance-candidates 179 \
    --guidance-start 4.0 --guidance-end 8.0 \
    --steps 20 --height 1024 --width 1024 --low-memory
```

Outputs: `data/first-sana-run.png` and `data/runs/first-sana-run/result.json`
with the full score trace. All tunable values are CLI arguments; no code edits
are needed to run a different prompt or budget. `--method guidance-scale` is
the hard-mode winner locally; `--method evolution --iterations 178 --islands 1`
is the smooth-mode winner. Test both with the real CLIP/VLM verifier on SANA.

## Memory notes

- SANA transformer is cast to fp16; text encoder and VAE to bf16 (T4-safe).
- `--low-memory` uses `enable_model_cpu_offload()` instead of holding all
  weights on the GPU. Use it on Kaggle.
- Height and width must be divisible by 32; resolution binning is disabled so
  the requested size is exact.

## Local Mac troubleshooting

On this Mac, the pyenv Python 3.12.14 was built without lzma support, so
`torchvision` (and therefore `transformers`/`diffusers` SANA imports) failed
with `ModuleNotFoundError: No module named '_lzma'`. Homebrew already provides
liblzma through `xz`. Rebuild the same Python version with:

```bash
export CPPFLAGS="-I/opt/homebrew/opt/xz/include"
export LDFLAGS="-L/opt/homebrew/opt/xz/lib"
export PKG_CONFIG_PATH="/opt/homebrew/opt/xz/lib/pkgconfig:$PKG_CONFIG_PATH"
pyenv install -f 3.12.14
```

This preserves the existing virtualenv and installed packages.

## Distillation data (approved)

For the next Kaggle phase, teacher outputs may be paired with their prompts to
train the small student. Two ways to supply them:

- API access/credentials for Seedream, GPT or Google image generation, so we
  generate the (prompt, image) pairs ourselves; or
- an exported folder of already-generated images with a prompt sidecar JSON.

Either way, each sample must keep its exact prompt and source model name in the
dataset record. Provider terms still apply to how generated images may be used.

The easiest path is `python -m tinylab assemble-teacher --downloads images`,
which writes sidecars automatically from the filename and model folder. If you
index files manually instead, save each image as `name.png` with `name.json`:

```json
{
  "prompt": "a red cube on a blue sphere, studio light",
  "model": "seedream-5-pro",
  "source": "llm-arena"
}
```

If a blind arena hides the model name, use `"model": "unknown"`. Then index
the exports locally:

```bash
python -m tinylab ingest-teacher --input ~/Downloads/arena-images --out data/teacher
```

This writes `data/teacher/manifest.json` with deduplicated, provenance-tagged
samples. Copy that folder into the Kaggle dataset when you are ready to train.

## What is not done here

- Broad dataset collection, recaptioning and filtering (PRD Phase 4).
- Training/continue-training SANA on that dataset.
- Replacing the CLIP proxy with Qwen2.5-VL preference scoring.

Those are the next Kaggle steps once you confirm access and data terms.
