# Teacher data: first batch from LLM Arena

## How many images

| Stage | Images | Purpose |
|---|---|---|
| **Minimum useful** | **150–200** | Validate the distillation pipeline and see whether the student improves at all |
| Good first set | 500–1,000 | Train a usable first small general model |
| Strong set | 2,000–5,000 | Approach the target quality ceiling for a 1–2B student |

Start with **150 images**. Do not try to collect thousands before testing — the
method may need changes, and manual arena generation is slow.

## Folder layout and filenames

I created `images/` with one subfolder per model. Save each downloaded image
as `<prompt_id>__<number>.<ext>` inside the matching model folder:

```
images/
  seedream-5.0-pro/p01__01.png
  seedream-5.0-pro/p01__02.png
  qwen-image-2.0-pro-2026-06-22/p02__01.png
  ideogram-4.5/p07__01.png
  ...
```

`p01`–`p12` are the prompt IDs below; the number after `__` just distinguishes
multiple generations of the same prompt. The assembler reads the prompt text
from `docs/teacher_prompts.json` and writes the sidecars for you.

## Which model to use first

Use **explicitly selected models**, not the `Max` router: with a router you
cannot know which model produced the image, and provenance is required.

Priority from your list:

1. **`seedream-5.0-pro`** — primary teacher, closest to the target look. Use it
   for about half the first batch.
2. **`qwen-image-2.0-pro-2026-06-22`** — strong composition and prompt
   adherence; good for multi-object scenes.
3. **`ideogram-4.5`** — text/typography specialist; use it for the text-heavy
   prompts below.
4. **`grok-imagine-image`** and **`flux-3-image-klein`** — diversity and
   photorealism; use for the remaining prompts.

Suggested split for the first 150 images:

| Model | Images |
|---|---|
| seedream-5.0-pro | 60 |
| qwen-image-2.0-pro-2026-06-22 | 35 |
| ideogram-4.5 | 25 |
| grok-imagine-image | 15 |
| flux-3-image-klein | 15 |

Save the exact model string shown in the arena in the sidecar `model` field.

## Hard prompts (use these first)

Copy the prompt text **exactly** into the JSON sidecar.

1. A vintage bakery storefront with a hand-painted sign that reads "SUNRISE BAKERY" in gold letters on dark green wood, early morning light, straight-on view, legible typography.
2. Three objects on a wooden table: a red cube to the left of a blue sphere, and a small green cylinder behind the sphere. Soft studio shadows, high detail, clear spatial relationships.
3. Two similar ceramic mugs side by side: one matte black with a gold handle, one glossy white with a blue rim. Marble surface, shallow depth of field.
4. Exactly five yellow roses in a clear glass vase, three fully open and two closed buds, on a sunlit windowsill, photorealistic.
5. A narrow cobblestone street in old Prague at dusk, low camera angle, reflections on wet stones, warm lantern light, photorealistic.
6. A baker's hands kneading dough on a floured wooden counter, natural skin texture, detailed fingers, soft window light, close-up.
7. A 1970s retro movie poster with the exact title "NEON CITY" in large bold letters, a rainy street at night, cinematic lighting.
8. A luxury perfume bottle labeled "AURORA No.7" in an elegant serif font, amber glass, on a mirror beside a single rose, studio product photo, 85mm lens.
9. A kitchen with no windows, exactly four chairs around a round table, and a fruit bowl containing exactly two apples and one orange, overcast light.
10. A labeled cross-section diagram of a honeybee with arrows and the exact labels "wing", "thorax", "abdomen", clean white background.
11. A small bookstore interior with shelves of books, a cat sleeping on a stack of books in the foreground, warm lamp light, wide-angle view, sharp detail throughout.
12. A product photo of a silver wristwatch on a dark slate surface, the watch face showing "10:10", macro detail, soft reflected highlights.

Prompt families: text rendering (1, 7, 8, 10, 12), composition and relations
(2, 3, 9), counting (4, 9), photorealism and lighting (5, 6, 11). Rotate the
same prompt across several models — paired outputs for one prompt are more
useful than one image per prompt.

## Rules for downloads

- Text-to-image only for this first batch. Skip edit/reference/image-to-image
  modes until the basic pipeline works.
- Save the original download, not a screenshot with UI around it.
- Prefer square 1024px images.
- Keep the exact prompt — it is already stored in `docs/teacher_prompts.json`.
- If a blind comparison hides the model name, put the image in an `unknown`
  subfolder; the assembler will label it accordingly.

After downloading, run one command:

```bash
python -m tinylab assemble-teacher --downloads images --out data/teacher
```

It writes every sidecar, deduplicates, and produces
`data/teacher/manifest.json`. No manual JSON editing is needed.
