# Shared training frontend

Install the current product and exact shared core in a separate environment as
shown in README.md. The installed `moss` and `moss-cpu-fixture` profiles use
`particle-slider train`, the merged isolated execution API, and a product-owned
native worker/factory. Fresh jobs use the joint2 winner (`particle-joint2-r16-v1`): the shared-net rank-16 generator and the joint2 comparator critic, with stock ParticleGAN 0.20.1 unified_v22 updates on core 0.20.1.

`moss` is source_only: CPU source and software checks do not qualify pretrained
CUDA/BF16/offload/media output. Its execution keeps the existing pinned model,
CUDA-only and local-files-only defaults. An allocation-free `--check` verifies
the recipe, complete resume-file presence and exact source/runtime closure; it
does not load a pretrained model or promise device/model readiness.

`moss-cpu-fixture` is fixture: it requires `dummy=true`, device cpu, at most 20
updates, 64px and four rollout positions. The paired profile fixes rank 16 and batch 2; the explicit historical HNDL fixture limits rank and batch to 4. It uses a tiny random
native MOSS architecture; no model files are downloaded. It writes ordinary
shared-game full checkpoints and portable adapter exports labelled dummy=true.
The shared dispatcher owns process isolation and output/progress bookkeeping;
the product owns native model construction, GAN artifacts and source admission.
Native workers support periodic checkpoints and same-cohort resume. Training
uses the current weights without EMA. Fresh Joint2 workers and the CLI run
`paired_raw.train_to_budget`. It saves unmodified FULL checkpoints, then
applies Export V2 once to the serving adapter using the signed training
responses. One prompt triplet supplies a single calibration group. Its
report cannot estimate generalization to other prompts.

Keep `adapter.safetensors`, `adapter.safetensors.export-v2.json` and
`slider.json` together for verified reuse. The serving file remains a
native RAW artifact even when its up projections changed. A completed resume
reuses that file. Historical checkpoints lacking an export policy retain
their original RAW behavior. The archived low-level training functions in
`paired.py` and `paired_joint2.py` remain available for source-bound replay.
`--stop-after` is a session-only API and is not advertised here.

The old machine-local bridge on feat/unified-training-command-20261104 is a
separate source-bound experiment and is unchanged. Its provenance does not
qualify this portable factory. Historical source cohorts remain separate.

Historical `hypergan-hndl-v3-pg095` full-state checkpoints require their original core 0.13.0 and ParticleGAN 0.9.5 environment.
