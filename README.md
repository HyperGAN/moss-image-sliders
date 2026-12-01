> **Calculated memory planning:** training **32 GiB VRAM / 76 GiB host RAM** (512×512, B=4, BF16 DiT/TE; FP32 VAE/adapter/critic); sampling **52 GiB VRAM / 76 GiB host RAM** (1024×1024). See [MEMORY.md](MEMORY.md) for checkpointed/phase variants, attention fallback and exact limits. These are conservative calculated budgets, not measured peaks.

# MOSS-Image Sliders

Signed concept LoRA controls for pinned OpenMOSS MOSS-Image-SFT. The current
`moss-image-sliders 0.4.0.dev0` package and `moss-sliders train` use official
**ParticleGAN 0.11.0**, shared **particle-sliders-core 0.15.1** at
`c13890f8e2a1ecf1dc8eb9f2a37f9187cb9fea78`, HyperGAN develop builder
`5f368a3770cf5bdae0448995c9f76e29af8049f7`, and HNDL 0.10.0. Actual HNDL
attention LoRA and the shared spatial field critic execute the public
`bispf_optimized` adapter GAN; the shared core owns losses, optimizers,
sampling and full-state checkpoint validation. **There is no particle bank**:
`particles=None` is the legitimate adapter-only generator arm.

Training, evaluation, exports and inference use RAW current weights. Do not
maintain model/adapter EMA, average checkpoints or compare/select EMA weights.
The public MOSS recipe exposes no host EMA option; do not add unsupported
`ema_decay` fields or inference-selection flags. Historical artifacts retain
their original provenance.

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
This documentation changes no defaults, public factory qualification, code or weights.
Model loading still requires CUDA and defaults to local cached weights. Old weights, four historical controls, MSE pilots and
PG0.9.0/0.9.1 run records retain their original objective/version and are not
retrained by this package update. [Migration and exact limits](docs/pg095-current.md).

## Install the current CPU runtime

The package supports Python 3.11–3.12. This hash-checked runtime lock is specifically
for CPython 3.12/Linux x86-64 and uses the official Torch 2.13.0+cpu archive.
Create a new environment; never repin an active campaign:

```bash
python3.12 -m venv .venv-cpu
. .venv-cpu/bin/activate
python -m pip install --require-hashes -r requirements-runtime-cpu.lock
python -m pip install --no-deps 'particle-sliders-core[serialization] @ git+https://github.com/HyperGAN/particle-sliders.git@c13890f8e2a1ecf1dc8eb9f2a37f9187cb9fea78#subdirectory=packages/particle-sliders-core'
python -m pip install --no-deps 'hypergan @ git+https://github.com/HyperGAN/HyperGAN.git@5f368a3770cf5bdae0448995c9f76e29af8049f7'
python -m pip install --no-deps .
python -m pip check
moss-sliders --help
moss-sliders smoke --receipt outputs/gan-smoke.json
```

`moss-hndl` remains a compatibility command for the same current native path.
`profiles/hypergan-hndl` no longer selects a different core from the base package.
The old root `uv.lock`/`requirements-cpu.lock` and base PG0.9.1 lock are archived
unchanged in [profiles/legacy-pg091](profiles/legacy-pg091/README.md).

**UI installation remains blocked**: Gradio 6.30 requires Pillow<13 while this
package keeps Pillow>=13. Do not add `.[ui]` or use the archived full/UI lock as a
current environment. The security floor is preserved.

## One training command

The merged core frontend discovers the installed product profiles:

```bash
particle-slider train --config examples/warm-light.json --profile moss --check --no-reporting
particle-slider train --config examples/warm-light.json --profile moss --out /new/run
```

The general native frontend profile retains its `source_only` runtime status;
the scoped research measurement above does not change that metadata. `--check`
validates recipe/runtime sources without loading weights.
Execution uses this product's native factory and existing CUDA/local-cache gate.
To run the bounded CPU architecture fixture, explicitly select its profile and
`dummy=true` recipe:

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

The example JSON recipes explicitly name `engine_gan_only`, ParticleGAN `0.11.0`,
`bispf_optimized`, and batch size. Recipes from the old MSE trainer fail validation.
Training and inference preflight the full native chat template before any
encoder forward. An over-budget prompt fails instead of being silently truncated.

```bash
moss-sliders train --config examples/warm-light.json \
  --output checkpoints/new-gan-run --device cuda:0
```

Model loading is local-only unless `--download` is explicitly supplied. Real runs
require coordinator GPU admission. For each frozen neutral rollout state the two
signed teachers are `base +/- strength * (positive - negative)`. The student uses
the neutral caption. Critic conditions contain mask-weighted normalized neutral
Qwen features plus native time, sign and strength. Frozen edit RMS from training
states sets the response coordinate scale; no reconstruction/MSE loss is trained.
The shared recipe owns both optimizers and its public adversarial/penalty terms.
The four-step rollout uses the actual SFT scheduler grid approximately
`[1000, 910, 717, 24]`; rendering below uses a distinct 50-step grid. See
[the verified scheduler review](docs/sft-scheduler-review-20261031.md) for both
grids, historical provenance and the remaining native quality gap.

The output is a new directory containing `run.json`, metrics, immutable full-game
checkpoints and an `adapter/` portable v2 export. For an interrupted run, use a new
output directory and the original full checkpoint and unchanged recipe:

```bash
moss-sliders train --config examples/warm-light.json \
  --resume checkpoints/new-gan-run/checkpoints/step-000010 \
  --output checkpoints/resumed-gan-run --device cuda:0
```

Resume restores actual completed steps, both optimizers, critic, adapter, model
RNG, independent noise/row streams, shuffled orders, cursors and exposure counts.
The total budget remains the original recipe's budget. Model, prompt, conditioning,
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

The UI is currently blocked by the dependency conflict described above. Its existing
code serializes requests, binds to 127.0.0.1, and creates no public share link; this
is not a current installation or UI qualification claim.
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

Studio samples a saved adapter with `moss_sliders.sampling.render`. This
entry point preserves both classifier-free guidance prompts, accepts signed
slider strengths and routes FLUX.2 VAE inputs to Accelerate's execution
device when the pipeline uses CPU offload.
