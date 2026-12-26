> **Calculated memory planning:** training **32 GiB VRAM / 76 GiB host RAM** (512×512, B=4, BF16 DiT/TE; FP32 VAE/adapter/critic); sampling **52 GiB VRAM / 76 GiB host RAM** (1024×1024). See [MEMORY.md](MEMORY.md) for checkpointed/phase variants, attention fallback and exact limits. These are conservative calculated budgets, not measured peaks.

# MOSS-Image Sliders

Fresh Joint2 fits use [Export V2](TRAINING.md) for delivery. They save the
original FULL checkpoint first, then fit a correction using the training
responses. The serving adapter keeps its native RAW format. Use this file
and its receipt for new distillations. The memory estimates above exclude
the new calibration step.

Fresh `moss-sliders train` and `particle-slider train --profile moss` jobs use the `particle-joint2-r16-v1` profile, the current leaderboard winner, on the pinned MOSS-Image transformer. Every native attention Q/K/V/O projection has its own rank-16 down, router (width 16) and zero-initialized up (alpha 8). All branches share one width-384 mixing net and one 256×4 particle bank. The width-128 joint2 critic reads each [candidate, target, neutral] triplet at every native velocity position in one spectrally normalized encoder and scores `0.5 * (J(c, t, n) − J(t, c, n))`, mean-pooled, so the target itself scores exactly zero. Particle Sliders core 0.20.1 and ParticleGAN 0.20.1 own the unified_v22 updates with sigma 0.15, response scale 1 and RAW weights. Archived `anima-2b-v2` (cycle28) RAWs still load, and an explicit `"profile": "anima-2b-v2"` recipe still rebuilds the archived game. A FULL checkpoint records the sha256 of every source file that defines its bound classes, so an archived FULL resumes with the product revision that wrote it; RAW loading is unchanged. The cycle28 code in `moss_sliders/paired.py` is kept byte-identical; joint2 lives in `moss_sliders/paired_joint2.py`.

A two-update fit on the pretrained MOSS transformer exercised all 168 denoising projections. Reloading the RAW reproduced the −1, 0 and +1 native velocity responses bit for bit. [Machine receipt and RAW digest](docs/paired-native-smoke.json); that run predates the joint2 port and used the cycle28 profile.

Pass three prompts as in [examples/prism-motion.json](examples/prism-motion.json). Fresh defaults are 448 updates on a 1024-step horizon, batch 2 and seed 1. The generator, critic and particle learning rates are 0.00075, 0.009 and 0.03. A FULL checkpoint restores the optimizer and training streams. The standalone RAW exports (`moss-image-joint2-raw-v1`) contain the bank, shared net and branches used for inference.

Explicit older recipes and full checkpoints use their original environments. The HNDL 0.11 profile and historical linear adapter loader are retained.

**Current finished-image guidance:** use existing Character Appeal **G0.001 RAW32**,
fixed D `0.018000000000000002`, no bank, native256 BF16/rank2/horizon128.
The primary four-case intended-effect ON−OFF mean is `0.0026179340978463492`.
Its separate fresh result is weaker, **`−0.003141462802886963`**; keep it visible
without pooling, reranking or requiring another confirmation. The primary best-tested
choice remains G0.001. [Exact scope and supported options](docs/finished-output-learning-rates.md)
· [portable values](docs/finished-output-rate.json). Reuse the saved RAW and scores.
RAW-only behavior remains explicit; this host has no `ema_decay` option.

The earlier PG0.9.5 native256 RAW128 **response-SSE diagnostic** selected G0.0001,
D `0.018000000000000002`, no bank. Its development `0.9907276965` and held-out
`0.9091853181` remain in [the historical record](docs/learning-rates.md#measured-native256-pg095-preset).
These measurements retain their historical recipe and cohort.
Model loading still requires CUDA and defaults to local cached weights. Old weights, four historical controls, MSE pilots and
PG0.9.0/0.9.1 run records retain their original objective/version and are not
retrained by this package update. [Migration and exact limits](docs/pg095-current.md).

[Measured Sliders GPU jobs](MEMORY.md#measured-sliders-provider-jobs) · [Provider JSON](docs/modal-provider.json)

## Install the current runtime

Install from the product checkout in a new Python 3.11 or 3.12 environment. `python -m pip install .` resolves the product's pinned shared core and ParticleGAN release. Run `moss-sliders smoke --steps 2` for a tiny native CPU fit, exact FULL replay and signed RAW reload. A real fit uses CUDA and the pinned local MOSS checkpoint.

The archived HNDL environment is specified in [profiles/hypergan-hndl](profiles/hypergan-hndl). Run `moss-hndl` there for the explicit native HNDL profile.
CI runs the current runtime tests and the archived HNDL tests in separate environments. In the archived environment, run `python -m pytest -m hndl_archive` to test that profile.

To install the optional local web UI, run `python -m pip install ".[ui]"`
after installing the base runtime. Gradio 6.34 supports the Pillow 13 version in
the CPU lock.

## One training command

The merged core frontend discovers the installed product profiles:

```bash
particle-slider train --config examples/prism-motion.json --profile moss --check --no-reporting
particle-slider train --config examples/prism-motion.json --profile moss --out /new/run
```

The general native frontend profile retains its `source_only` runtime status;
the scoped research measurement above does not change that metadata. `--check`
validates recipe/runtime sources without loading weights.
Execution uses this product's native factory and existing CUDA/local-cache gate.
To run the historical HNDL CPU fixture, use its pinned environment and explicitly select the fixture profile and recipe:

```bash
particle-slider train --config examples/cpu-fixture.json --profile moss-cpu-fixture --out /new/cpu-fixture --no-reporting
```

Resume accepts a complete source-compatible checkpoint directory using `--resume`.
The original `moss-sliders train --config ... --output ...` interface remains.
Neither training command searches learning rates, renders images or publishes
weights. [Unified execution details](TRAINING.md).

## Samples

**Start around magnitude 0.35 for this lighting pilot.** Each row keeps its prompt,
seed, 512 × 512 resolution, 50 Euler steps and CFG 3 fixed; only signed adapter
strength changes. The controls run **cool → off → warm**. These are actual model
outputs from the same trained adapter, not color-filtered or blended previews.

### Lighting warmth · gentle

**Cool · −0.35** → **Off · 0** → **Warm · +0.35**

![Lighting warmth: cool minus 0.35, base zero, warm plus 0.35](assets/lighting-warmth/gentle.png)

Full resolution: [−0.35](samples/lighting-warmth/teapot/minus-0.35.png) ·
[Off](samples/lighting-warmth/teapot/off.png) ·
[+0.35](samples/lighting-warmth/teapot/plus-0.35.png)

<details><summary>Prompt and seed</summary>

A ceramic teapot on a wooden table, studio photograph.

Seed: `42`. This is the neutral caption from the training triplet.

</details>

### Lighting warmth · full strength and held-out scene

**Cool · −1** → **Off · 0** → **Warm · +1**

![Full-strength lighting warmth: teapot seed 42 above and held-out cup and book seed 84 below](assets/lighting-warmth/full-strength.png)

Full resolution, teapot: [−1](samples/lighting-warmth/teapot/minus-1.png) ·
[Off](samples/lighting-warmth/teapot/off.png) ·
[+1](samples/lighting-warmth/teapot/plus-1.png)

Full resolution, held-out cup/book: [−1](samples/lighting-warmth/held-out-cup-book/minus-1.png) ·
[Off](samples/lighting-warmth/held-out-cup-book/off.png) ·
[+1](samples/lighting-warmth/held-out-cup-book/plus-1.png)

<details><summary>Prompts and seeds</summary>

Top row: A ceramic teapot on a wooden table, studio photograph.

Seed: `42`.

Bottom row: A white porcelain cup beside an open book on a wooden desk, studio photograph.

Seed: `84`. This scene was not used in training.

</details>

The cool-to-warm direction is visible in both scenes. **Full strength also changes
geometry and composition:** the +1 teapot changes its handle/spout, and the −1
held-out cup loses its handle. This is not clean relighting. The moderate ramp retains
the teapot's shape much better, with small texture changes. These are development
examples from one training triplet, not a final-test benchmark or a general quality claim.
Zero strength matches the separately rendered [adapter-free baseline](samples/lighting-warmth/teapot/adapter-free.png)
pixel for pixel on the teapot scene.

<details><summary>Training, inference and provenance</summary>

Base: [MOSS-Image-SFT](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT), pinned to
`fc5de0d56fc910cbca6f6625a70f5f582b26deb1`. Training and rendering code:
[`a6f5cd0`](https://github.com/HyperGAN/moss-image-sliders/commit/a6f5cd06aa561d0edd495656509a712c6c4b8ead).
Generated 2026-10-17 on one RTX A6000.

Training: 60 updates; rank/alpha 4; LR 0.0003; direction strength 1; seed 42;
512px; four-step frozen neutral rollouts; token cap 256; frozen DiT base and text
encoder. Neutral caption: `A ceramic teapot on a wooden table, studio photograph.`
Positive caption adds `warm golden lighting.`; negative adds `cool blue lighting.`
Exact strings and file SHA256 values are in the [provenance manifest](samples/lighting-warmth/provenance.json).

The executed objective is signed LoRA contrastive velocity distillation. At the same
latent and timestep, frozen teachers give `delta = v(positive) - v(negative)` and
`base = v(neutral)`. The neutral-caption student at signs +1 and −1 minimizes the mean
of the two velocity MSEs against `base + delta` and `base - delta` respectively.
There is **no discriminator, adversarial loss, or ParticleGAN/BISPF call** in this
pilot's executed training path. Scale zero bypasses the adapter exactly.

Inference: fresh matched-seed CPU generator for each strength; 50 steps; CFG 3;
scheduler shift 5; negative prompt empty; negative branch skips layer 22. PNGs are
published unchanged, with contact-sheet labels added outside the generated images.
Only examples and their documentation/provenance are published here; the trained
adapter and private result bundle remain private.

</details>

## Train a concept

The fresh example uses the paired-form defaults. The older warm-light and watercolor JSON files explicitly name their HNDL recipe and require its archived environment.
Training and inference preflight the full native chat template before any
encoder forward. An over-budget prompt fails instead of being silently truncated.

```bash
moss-sliders train --config examples/prism-motion.json \
  --output checkpoints/new-gan-run --device cuda:0
```

Model loading is local-only unless `--download` is explicitly supplied. Real runs
require coordinator GPU admission. For each frozen neutral rollout state the two
signed teachers are `base +/- strength * (positive - negative)`. The student uses
the neutral caption. Each paired critic condition contains the complete signed
target velocity followed by the matching neutral velocity. The response scale
is 1 and the shared real/fake reference noise uses sigma 0.15.
The shared recipe owns both optimizers and its public adversarial/penalty terms.
The four-step rollout uses the actual SFT scheduler grid approximately
`[1000, 910, 717, 24]`; rendering below uses a distinct 50-step grid. See
[the verified scheduler review](docs/sft-scheduler-review-20261031.md) for both
grids, historical provenance and the remaining native quality gap.

The output is a new directory containing `run.json`, metrics, immutable full-game
checkpoints and an `adapter/` directory with a self-contained joint2 RAW export. For an interrupted run, use a new
output directory and the original full checkpoint and unchanged recipe:

```bash
moss-sliders train --config examples/prism-motion.json \
  --resume checkpoints/new-gan-run/checkpoints/step-000010 \
  --output checkpoints/resumed-gan-run --device cuda:0
```

Resume restores actual completed steps, both optimizers, critic, adapter, model
RNG, independent noise/row streams, shuffled orders, cursors and exposure counts.
The optimizer horizon stays at 1024. The requested stop can be extended up to that horizon. Model, prompt, conditioning,
source, runtime, recipe or objective changes fail closed. Adapter-only exports and
legacy MSE optimizer packets cannot resume a GAN run. Existing source-bound native
campaign checkpoints must continue under their original admitted runtime; package
relocation is a new lineage and requires a new cohort or reviewed migration.

## Historical frozen campaign caches

Cached campaigns require their original PG/core/product source cohort. Current
`train-campaign` fails before any model load; its old shared campaign module is
not part of the current core. Continue historical campaigns from the exact
recorded environment or [legacy reproduction instructions](profiles/legacy-pg091/README.md).
The current native factory builds signed frozen rollouts through the supported
shared API. No cache, run directory or old artifact was modified.

## Render a matched-seed ramp

```bash
moss-sliders infer --adapter checkpoints/new-gan-run/adapter \
  --prompt 'A ceramic teapot on a wooden table, studio photograph.' \
  --scales -1 -0.5 0 0.5 1 --seed 42 --steps 50 --guidance 3 \
  --width 1024 --height 1024 --output outputs/gan-ramp --offload
```

The render default stays at 50 steps. To exercise the same four-step scheduler
grid used by the example's frozen training rollouts, use a separate diagnostic
output directory:

```bash
moss-sliders infer --adapter checkpoints/new-gan-run/adapter \
  --prompt 'A ceramic teapot on a wooden table, studio photograph.' \
  --scales -1 -0.5 0 0.5 1 --seed 42 --steps 4 --guidance 3 \
  --width 1024 --height 1024 --output outputs/gan-ramp-four-step --offload
```

This reproduces the scheduler grid, not a pretrained quality result or the neutral
training trajectory. The 50-step example and all strength defaults remain unchanged.

Inference and UI execute the shared MOSS response backend. CFG adapts only the
conditional branch, keeps the empty-prompt branch frozen, and disables negative
layer skipping. Each strength gets fresh identical-seed FP32 noise and a fresh
copy of the native scheduler. The shared decoder retains native VAE normalization
and unpacking. At zero, latents match an unattached native baseline under this
same no-skip protocol. Historical v1 adapters remain readable; their appearance
can differ under the corrected CFG protocol. Raw source-bound campaign exports
require validation with their original `MossCampaignRun.load_adapter` and explicit
conversion to portable v2, rather than guessing their parameter mapping.

The optional UI can be built with `moss_sliders.ui.build_ui` using a prepared
pipeline and adapter. It serializes requests and its launcher binds to
`127.0.0.1`.
The native BF16 RAW-response evidence above is limited to its declared 256×256
cohort. Real VAE output, offload hooks, production-resolution sampling, peak-memory
generalization and visual quality remain outside it. No trained weights are published.


## Explicit cached fresh initialization

The additional [`moss_sliders.scoped` owner API](SCOPED.md) accepts already
completed native response rows for a newly declared fresh cohort, strict FULL
restore, and RAW-native inference. Four new installed software cases passed
with one tiny update; the original hatchling build and full pretrained/public
execution remain unqualified. Existing commands, defaults, cohorts and measured
learning-rate results are unchanged.

## Merge signed adapters

The static LoRA merge below applies to historical linear adapters. A joint2 (or archived cycle28) RAW carries its nonlinear branches, shared net and shared cloud as a standalone native artifact.

With the core merge CLI installed, pass the `adapter.safetensors` inside
each native MOSS export alongside its `slider.json`. To make a trained adapter
portable to a file-only catalog, call `moss_sliders.merge.export_portable(source, destination)`.
This embeds its verified manifest and checks every tensor after reloading. The result is one self-contained `.safetensors`
accepted by the same `moss-sliders` rendering path. The writer concatenates
the input ranks and applies each signed gain and its original alpha/rank
to the corresponding up factor. The result uses the normal slider scale.

Install the `merge` extra and run the core command.

```sh
particle-slider-merge --model moss-image --slider first/adapter.safetensors 0.6 --slider second/adapter.safetensors -0.35 --out combined.safetensors
```

Standalone inference, the local UI, and Studio sample saved adapters through
`moss_sliders.sampling.render`. It preserves both classifier-free guidance
prompts and signed slider strengths. Under CPU offload, it routes FLUX.2 VAE
inputs to Accelerate's execution device.

### Training and preview on a single 24 GB GPU

For the [measured, bounded Modal profile](MEMORY.md#measured-fit-and-preview-on-modal-14-december-2026),
use one A10, one physical core and a 3 GiB host limit. Stage the pinned
checkpoint in the local Hub cache. Predeclare the preview
prompts so the text encoder can leave memory before the transformer loads.
Use the same token budget during sampling. Preview prompts remain separate
from the neutral, positive and negative training contexts.

```python
from pathlib import Path
from moss_sliders import paired_joint2, paired_raw
from moss_sliders.inference import render
from moss_sliders.staged import open_batch, open_preview

cfg = paired_joint2.validate(dict(
    neutral="A studio photograph of fruit",
    positive="A monochrome photograph of fruit",
    negative="A vivid color photograph of fruit",
    steps=32, seed=107, resolution=512, rollout_steps=4,
))
prompts = ["a scarlet macaw on a branch", "a vintage yellow car", "a vase of blue flowers"]
pipe, run = open_batch(cfg, prompts)
output = Path("new-moss-fit")
try:
    paired_raw.train_to_budget(run, output, cfg)
finally:
    run.slider.detach()
    del run

slider = open_preview(pipe, output / "adapter")
try:
    for index, prompt in enumerate(prompts):
        for scale in (0, 3):
            image = render(pipe, slider, prompt, scale=scale, seed=8100 + index,
                           width=512, height=512, steps=20, guidance=3,
                           max_sequence_length=cfg["max_sequence_length"])
            image.save(f"preview-{index}-{scale}.png")
finally:
    slider.detach()
```

Use a new output directory for each fit. The memory table predates Export V2.
Its peak and timing measurements cover the earlier training and preview only.

Fresh Joint2 CLI, worker and staged fits save the unmodified FULL checkpoint
before Export V2 calibrates the output projections using only training responses.
MOSS has a single prompt triplet. Both signs and all timesteps belong to one
group, so the report has no grouped cross-validation or validation damping.
The gate may leave the weights unchanged. The exported file still uses the
native signed slider scale.

Use `adapter/adapter.safetensors` for previews and as the parent for
distillation. Keep its adjacent `.export-v2.json` receipt and `slider.json`.
For a new standalone distillation, call
`paired_raw.load_teacher(transformer, path, expected_sha256=parent_sha)`
with the SHA-256 recorded for the delivered file, then detach the slider
when capture finishes. Historical checkpoint resumes retain their original
export behavior. The low-level `paired_raw.save_raw` function takes a snapshot
without fitting a correction.
