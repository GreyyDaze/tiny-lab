# From rock age to our algorithm — plain English

## 1. The big idea, from the start

**Rock age:** people wanted pictures. They drew on cave walls.

Then came cameras — pictures of real things.

Then computers — pictures made from pixels.

**Today:** you type words like “a red cube on a blue sphere” and a computer
makes a picture. That is called **AI image generation**.

Big systems like Google's and GPT's image models do this very well, but they
are huge. Our dream is different:

> Make a **small general model** — good at many kinds of pictures, small enough
> to run on a Mac or on free Kaggle, and ours to use in projects.

---

## 2. The six words you need to know

| Word | Plain meaning |
|---|---|
| **Prompt** | Your words: what you want in the picture |
| **Noise** | TV static — random dots |
| **Model** | The computer “brain” that turns static into a picture |
| **Diffusion** | The slow cleaning process: static → blurry shapes → picture |
| **Verifier / critic** | A second brain that says “this picture is good / bad” |
| **Search** | Trying many versions and keeping the best one |

Image generation starts from noise. The model cleans it step by step. At the
end there is an image. A verifier scores it. Search means doing this many times
and choosing the winner.

---

## 3. Why we did not start with the real model

Real models are big and slow. So we built a **tiny playground** called
`tiny-lab` on your Mac.

Instead of real photos, the playground uses fake pictures: colored squares and
circles on a dark background. A prompt is something like:

> “red square left, blue circle right”

Experiments take seconds. If an idea fails here, we throw it away before
spending hours on Kaggle.

The playground has:
- one command: `python -m tinylab`
- a toy “diffusion” that cleans 32×32 pixel pictures
- a verifier that checks if the colors, shapes and positions are right
- JSON files that record every experiment

---

## 4. What we tried, and what happened

We tested many ways to find better starting noise.

| Method | Plain meaning | Result |
|---|---|---|
| baseline | one try | weak |
| best-of-N | try many, keep best | good |
| evolution | mutate the best, try again | better |
| tuned evolution | sigma 1.5, 56 tries | **best: 0.7810** |
| CMA-ES | smarter mathematical search | close, not better |
| learned critic | a small brain scoring pictures | failed — wrong reward |
| genetic crossover | mix good attempts together | 0.7722, below evolution |
| gradient guidance | push the picture with math | unstable |
| annealing | big changes early, small later | worse |
| guidance-scale | change how strongly words steer | worse |
| memory bank | reuse good starts from past prompts | worse |
| DPS | guide during cleaning with gradients | worse |
| RTPD | judge while cleaning, not only at the end | worse |
| RRD | remember your best past state and rewind if you get worse | 0.7808 — tied, not better |
| late crossover | mix good attempts only at the very end | 0.7738 — worse |
| island crossover | 3 independent chains, then mix diverse elites | 0.8384 — but used 3x compute |
| feedback evolution | adaptive step size from success/failure | 0.7158 — worse |

**Score note:** 0.7810 means about 78% quality on our toy verifier. It is a
number for comparing methods, not a claim that the pictures look real.

---

## 5. The new algorithm we invented: RTPD

**Full name:** Reward-Tilted Particle Diffusion.

**Important:** we made this name up ourselves. It is **not** a published
algorithm name. It describes what the code does. Similar ideas exist in
research (particle filtering, verifier-guided search), but this exact label is
ours.

### The idea

Old methods (best-of-N, evolution, CMA) judge only the **finished picture**.
If a path is doomed at step 1, they only find out at the end.

RTPD judges **while the picture is being made**.

Think of climbers on a mountain:

1. Start with 8 climbers (we call them **particles**).
2. Let them climb for a while — denoise a few steps.
3. Look at where they are. Score them with the verifier.
4. Copy the good climbers, remove the weak ones, add tiny random pushes.
5. Climb again. Repeat a few times.
6. Pick the best climber at the top.

In computer words: keep a group of noisy images, denoise them together in
blocks, score a predicted clean image at each block, resample the good ones
using weighted chance, add jitter, and continue.

### Why we thought it could beat the old best

The old best spends 57 tries as mostly separate dead ends. RTPD uses its
verifier calls *during* the process, so bad paths die early and good paths get
more compute. It does not need gradients, so it avoids the failure of the
learned critic.

### What actually happened

RTPD scored **0.7052** at best — much lower than 0.7810.

Reason: a half-cleaned picture does not tell you much about the final picture.
The verifier's early opinion was misleading, so the particles were steered the
wrong way. The idea was real, but it did not work at this scale.

### RRD — one more try

RRD means **Reward-Rewound Diffusion** (also our own name). New idea: each
attempt remembers its own best past picture. If it later gets worse, go back
to the best one and try again from there — like rewinding a game when you make
a bad move.

Full RRD failed (about 0.67). But when we put this "rewind" trick inside the
winning evolution method, it reached **0.7808** — almost exactly the same as
evolution's 0.7810. Very close, but not better, so we did not adopt it.

---

## 6. What works in the end

**Plain evolution** wins when the budget is fair:

- start with random noise
- make a picture and score it
- change the noise a little (sigma 1.5)
- try again 178 times (179 pictures total per prompt)
- always keep the best picture seen so far

Score: **0.8614** on seed 7 and **0.8634** on seed 11.

Island crossover looked better at first (0.8384) only because it used about
three times more generations. With the same 179-generation budget, plain
evolution wins. All the cleverer methods — crossover, feedback, rewind,
particles, learned critics — were tested and lost. Simple, stable search is
the answer at this scale.

---

## 6b. Hard mode — when the world is rugged

We added a harder verifier. It punishes nearly-correct images, wrong object
counts, noisy backgrounds and adds deterministic label noise. On this rugged
landscape the ranking flips:

| Method | Seed 7 | Seed 11 |
|---|---|---|
| **guidance-scale search (179 scales)** | **0.6965** | **0.6766** |
| RTPD | 0.6603 | 0.6472 |
| RRD-v2 / v3 | 0.6646 | 0.6511 |
| best-of-N | 0.6327 | 0.6305 |
| genetic crossover | 0.6136 | 0.6069 |
| plain evolution | 0.4921 | 0.5042 |

Guidance-scale search won on both seeds. It also won with a wider scale
grid (0.7061), a focused grid (0.7325) and a second rugged verifier (0.6578
vs best-of-N's 0.6232). So the win is not a seed, grid or verifier artifact.

There is no single "best method" for every situation:
- smooth oracle → greedy evolution wins
- hand-written rugged verifiers → sweeping guidance strength wins
- learned CNN critic → best-of-N wins slightly
- random verifier → no method finds real quality

So the algorithm must be chosen for the verifier family. The real SANA run
must test evolution, guidance-scale and best-of-N with its actual CLIP/VLM
verifier before fixing the Kaggle default.

---

## 7. What is behind the scenes

- **Your Mac:** Apple M1, 8 GB memory. Good for tiny tests, not for big models.
- **Kaggle:** free cloud computer with fast internet and T4 GPUs. Needed for
  the real SANA model run.
- **Local fix:** we rebuilt Python with `lzma` so SANA can import on the Mac.
- **GitHub:** the project lives at `github.com/GreyyDaze/tiny-lab`.
- **Kaggle notebook:** `deploy/kaggle_evolution.ipynb` is ready to run.
- **Teacher data:** images you download from LLM Arena are named
  `pNN__01.png` inside a model folder; one command assembles them.

---

## 8. Short version

We did not try to copy Google or GPT. We tried to find a **small, general,
our-own model**.

We built a tiny playground, tested many search tricks, and found that simple
evolution with more tries wins. We invented RTPD — judging pictures while they
are being made — but it did not beat evolution.

The next step is the real run on Kaggle with SANA, using the method that
actually works.
