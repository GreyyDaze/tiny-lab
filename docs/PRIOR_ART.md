# Prior art check — is our island-crossover variant new?

**Short answer:** the *exact combination* we implemented does not appear in the
papers found, but all of its ingredients already exist in the literature. This
is not a priority claim.

## Closest related work found

| Work | What it does | How our variant differs |
|---|---|---|
| **Inference-time Scaling of Diffusion Models through Classical Search** (arXiv 2505.23614) | Local Langevin search + BFS/DFS tree search at inference; studies verifier alignment | We use independent evolution chains and crossover, not tree search or Langevin |
| **Diffusion Crossover** (arXiv 2604.14790) | Defines evolutionary recombination as step-wise interpolation of DDPM noise sequences | Our crossover is a simple interpolation of final initial-noise latents with jitter, used as extra samples |
| **Open-Ended Evolution of Artistic Styles in Diffusion Models via Island Model** (ACM, DOI 10.1145/3712255.3734290) | Island-model GA on **prompt embeddings** with SDXL-Turbo and migration | Our islands evolve **initial noise latents**, use a final-image verifier, and add novelty-filtered crossover children |
| **InitNO** (CVPR 2024) | Optimizes initial noise using cross/self-attention scores | We use black-box verifier scores, not attention statistics |
| **Particle resampling / SMC for diffusion** (FK-steering, DAS, SVDD) | Resample particles during denoising with a reward | Our RTPD/RRD experiments covered this idea; island crossover only scores final images |

## What seems untested in the found work

Combining all of the following in one method:

1. several **independent** evolution chains over initial noise,
2. a **novelty filter** on their best latents,
3. crossover between **different islands**,
4. crossover children as **extra** samples while keeping the best-so-far,
5. a **black-box verifier** that only scores final images.

I did not find a paper describing exactly this variant. That makes it a useful
experiment, but not a claim of invention priority — the building blocks are
known.

## Feedback Evolution (FE) — prior-art note

Closest work found:

| Work | What it does | How FE differs |
|---|---|---|
| **EvoSearch: Scaling Image and Video Generation via Test-Time Evolutionary Search** (arXiv 2505.17618) | Evolutionary search over denoising trajectories with selection/mutation designed for SDE denoising and population diversity | FE is a **single-chain** hill-climb that adapts step size and velocity from final verifier feedback; no population and no intermediate-state scoring |
| **Heuristically Adaptive Diffusion-Model Evolutionary Strategy** (Wiley, DOI 10.1002/advs.202511537) | Integrates diffusion models with heuristic evolutionary strategies | FE's specific success/fail feedback rule on initial noise + final-image verifier was not found there |
| **LatSearch** (arXiv 2603.14526) | Latent reward-guided search with early evaluation of noisy latents | FE scores only the final image |
| **Noise trajectory search** (NeurIPS 2025) | Searches the sequence of injected noise vectors | FE searches one initial noise vector |

Adaptive step sizes and momentum/velocity updates are classical ideas in
evolutionary computation and optimization (for example CMA-ES and the 1/5
success rule). Applying that feedback rule to initial-noise evolution with a
black-box final-image verifier was not found as a published combination, but
the ingredients are well known — **not a priority claim**.

Experimental result: FE scored 0.7158 and 0.7284 on seeds 7 and 11, far below
plain evolution's 0.8614 and 0.8634 at the same budget. It is a negative result.

## Important experimental caveat

At equal generation budget, plain evolution beat island crossover locally
(0.8614 vs 0.8384). Novelty alone does not make the method better; the early
island win came partly from using roughly three times more generations. See
`docs/FINDINGS.md` for the full robustness checks.
