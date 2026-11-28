# Kaggle port

The locally validated winner — **latent evolution over the initial noise** — is
ported to SANA in `src/tinylab/kaggle.py`. It uses CLIP similarity as a verifier
proxy; a VLM critic can replace `load_clip_scorer` later.

## Prerequisites (need your input)

1. A Kaggle notebook with **GPU T4 ×2** and internet enabled.
2. `pip install -e '.[kaggle]'` inside that notebook.
3. Optional: Hugging Face token if you want to publish checkpoints/results.
4. Decision on whether teacher API outputs may be used for data distillation
   (check the provider's terms before using Seedream/GPT/Google outputs).

I cannot start or run a Kaggle session from this Mac — you will need to create
the notebook and run the command below.

## Command

```python
!git clone <your-repo-url> /kaggle/working/tiny-lab
%cd /kaggle/working/tiny-lab
!pip install -e '.[kaggle]'

!python -m tinylab kaggle-evolve \
    --name first-sana-run \
    --prompt "a ceramic mug on marble, soft studio light" \
    --out-dir /kaggle/working/data \
    --iterations 16 --sigma 1.5 --steps 20 \
    --height 1024 --width 1024 --low-memory
```

Outputs: `data/first-sana-run.png` and `data/runs/first-sana-run/result.json`
with the full score trace. All tunable values are CLI arguments; no code edits
are needed to run a different prompt or budget.

## Memory notes

- SANA transformer is cast to fp16; text encoder and VAE to bf16 (T4-safe).
- `--low-memory` uses `enable_model_cpu_offload()` instead of holding all
  weights on the GPU. Use it on Kaggle.
- Height and width must be divisible by 32; resolution binning is disabled so
  the requested size is exact.

## What is not done here

- Broad dataset collection, recaptioning and filtering (PRD Phase 4).
- Training/continue-training SANA on that dataset.
- Replacing the CLIP proxy with Qwen2.5-VL preference scoring.

Those are the next Kaggle steps once you confirm access and data terms.
