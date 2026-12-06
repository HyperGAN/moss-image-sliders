"""Cycle28 on native MOSS attention with paired adversarial velocity supervision."""
from dataclasses import replace
from hashlib import sha256
from importlib.metadata import version
import json
import math
from pathlib import Path

import torch
from torch import nn
from particle_sliders import anima_v2 as architecture
from particle_sliders.backends import ResponseRow, checkpoint_with_adapter_scale
from particle_sliders.anima_v2_game import AnimaV2Game
from particle_sliders.routed_mixer import Mixer

from . import MODEL_ID, MODEL_REVISION
from .gan import GanRun, restore_checkpoint, save_checkpoint
from .lora import TARGET
from .response_binding import MossResponseAdapter
from .training import sample_training_state

PROFILE = architecture.PROFILE
RAW = "moss-image-cycle28-raw-v1"
PG_VERSION = architecture.PG_VERSION
HORIZON = 1024
DEFAULTS = dict(profile=PROFILE, pg_version=PG_VERSION, preset=architecture.PRESET,
                objective="paired_form", steps=448, seed=1, batch_size=2, rank=16,
                lr=.00075, resolution=512, rollout_steps=4, strength=1., max_sequence_length=256)


def verify_runtime():
    actual = version("particlegan")
    if actual != PG_VERSION:
        raise RuntimeError(f"{PROFILE} requires ParticleGAN {PG_VERSION}; found {actual}")
    return dict(profile=PROFILE, pg_version=actual, **architecture.geometry())


def validate(config, *, fixture=False):
    cfg = DEFAULTS | config
    text_keys = {"neutral", "positive", "negative"}
    if set(cfg) != DEFAULTS.keys() | text_keys:
        raise ValueError("Expected three prompts and supported MOSS paired-form settings")
    if any(not isinstance(cfg[key], str) or not cfg[key].strip() for key in text_keys):
        raise ValueError("Expected three nonempty prompts")
    for key in ("profile", "pg_version", "preset", "objective", "batch_size", "rank", "lr"):
        if cfg[key] != DEFAULTS[key]:
            raise ValueError(f"{PROFILE} requires {key}={DEFAULTS[key]}")
    for key, low, high in (("seed", 0, 2**32-1), ("steps", 1, HORIZON),
                           ("rollout_steps", 2, 50), ("resolution", 16 if fixture else 256, 2048),
                           ("max_sequence_length", 1, 4096)):
        if type(cfg[key]) is not int or not low <= cfg[key] <= high:
            raise ValueError(f"Invalid {key} for MOSS paired training")
    if (cfg["resolution"] % 16 or type(cfg["strength"]) not in (float, int)
            or not 0 < cfg["strength"] <= 10):
        raise ValueError("Expected a multiple-of-16 resolution and finite positive strength <=10")
    return cfg


class PairedSlider(nn.Module):
    """The single bank and cycle28 projections owned by a signed MOSS adapter."""
    def __init__(self, transformer):
        super().__init__()
        modules = dict(transformer.named_modules())
        self.names = sorted(n for n, m in modules.items() if TARGET.fullmatch(n) and isinstance(m, nn.Linear))
        expected = {f"layers.{i}.proj.{p}" for i in range(len(transformer.layers)) for p in "qkvo"}
        if not expected or set(self.names) != expected:
            raise ValueError("Expected native Q/K/V/O projections on every MOSS layer")
        self._targets = [modules[name] for name in self.names]
        if any(getattr(m, "_moss_slider_attached", False) for m in self._targets):
            raise ValueError("A slider is already attached")
        self.particles = architecture.shared_particles(device=transformer.device)
        self.branches = nn.ModuleList([architecture.Cycle28Branch(m.in_features, m.out_features)
                                       for m in self._targets]).to(transformer.device)
        self.mixer = Mixer(transformer)
        self._checkpointed_blocks = []

    def attach(self):
        self.mixer.add("moss", self)
        self.mixer.transformer.requires_grad_(False)
        for module in self._targets:
            module._moss_slider_attached = True
        return self

    def at(self, scale):
        if not math.isfinite(scale) or abs(scale) > 3:
            raise ValueError("Expected a finite slider scale in [-3,3]")
        return self.mixer.scales({"moss": float(scale)})

    def checkpoint_blocks(self, network):
        for block in self.mixer.transformer.layers:
            self._checkpointed_blocks.append((block, block.forward))
            checkpoint_with_adapter_scale(block, network)

    def detach(self):
        for block, original in self._checkpointed_blocks:
            block.forward = original
            if hasattr(block, "_adapter_scale_checkpoint"):
                del block._adapter_scale_checkpoint
        self._checkpointed_blocks.clear()
        if self.mixer.handles:
            self.mixer.close()
            for module in self._targets:
                module._moss_slider_attached = False


def build_run(pipe, contexts, cfg, *, fixture=False):
    identity = verify_runtime()
    model = pipe.transformer
    identity.update(model=MODEL_ID, revision=MODEL_REVISION, fixture=fixture,
                    native_response="BCHW", conditioning=getattr(pipe, "_moss_training_context_identity", None))
    device = model.device
    devices = [device.index] if device.type == "cuda" else []
    if any(getattr(block, "_adapter_scale_checkpoint", False) for block in model.layers):
        raise ValueError("MOSS paired training requires an unwrapped transformer")
    original_flags = [p.requires_grad for p in model.parameters()]
    slider = None
    try:
        with torch.random.fork_rng(devices=devices):
            torch.random.default_generator.manual_seed(cfg["seed"])
            if devices:
                torch.cuda.default_generators[devices[0]].manual_seed(cfg["seed"])
            slider = PairedSlider(model).attach()
            critic = architecture.PairedFormCritic(model.config.latent_channels, channel_axis=1).to(device)
            receipt = architecture.initialize_fresh(slider, critic, seed=cfg["seed"], cohort_id="moss-image",
                                                    source_identity=identity, particles=slider.particles)
            backend = MossResponseAdapter(model, slider, model_identity=dict(
                identity, initialization_sha256=sha256(json.dumps(receipt, sort_keys=True).encode()).hexdigest()))
            neutral, positive, negative = contexts
            gen = torch.Generator("cpu").manual_seed(cfg["seed"])
            rows = []
            for position in range(cfg["rollout_steps"]):
                latent, time = sample_training_state(pipe, slider, neutral, gen, cfg["resolution"],
                                                     cfg["rollout_steps"], position)
                row = ResponseRow(neutral, positive, negative, latent, timestep=time,
                                  strength=cfg["strength"], guidance=1.)
                rows.extend(backend.prepare(replace(row, scale=sign)) for sign in (1., -1.))
            if all(torch.equal(row.target, row.neutral) for row in rows):
                raise ValueError("No native teacher response changed across the signed prompts")
            conditions = torch.cat([architecture.pair_condition(r.target, r.neutral, channel_axis=1) for r in rows])
            slider.checkpoint_blocks(backend.network)
            game = AnimaV2Game(
                backend, rows, critic, conditions=conditions, particles=slider.particles,
                response_domain="continuous_field", response_scale=architecture.RESPONSE_SCALE,
                preset=architecture.PRESET, sigma=architecture.SIGMA, total_steps=HORIZON,
                sampling="balanced", seed=cfg["seed"], batch_size=cfg["batch_size"],
                recipe_overrides={"lr": cfg["lr"], "d_lr_mult": .009/cfg["lr"], "prior_lr_mult": .03/cfg["lr"]})
        return GanRun(backend, game)
    except BaseException:
        if slider is not None:
            slider.detach()
        for p, flag in zip(model.parameters(), original_flags):
            p.requires_grad_(flag)
        raise


def train_to_budget(run, output, recipe, *, resume=None, checkpoint_every=32):
    from .paired_raw import save_raw
    if type(checkpoint_every) is not int or checkpoint_every < 1:
        raise ValueError("checkpoint_every must be positive")
    if resume is not None:
        restore_checkpoint(run, resume)
    if run.game.completed_steps > recipe["steps"]:
        raise ValueError("Checkpoint already exceeds the requested training budget")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    provenance = dict(recipe=recipe, resumed_from=str(resume) if resume else None,
                      initial_completed_steps=run.game.completed_steps)
    (output / "run.json").write_text(json.dumps(provenance, indent=2) + "\n")
    with (output / "metrics.jsonl").open("x") as metrics:
        while run.game.completed_steps < recipe["steps"]:
            line = json.dumps(run.step(), allow_nan=False)
            print(line, flush=True)
            print(line, file=metrics, flush=True)
            step = run.game.completed_steps
            if step % checkpoint_every == 0 or step == recipe["steps"]:
                save_checkpoint(run, output / "checkpoints")
    save_raw(run.slider, output / "adapter", {"recipe": recipe}, run.game.completed_steps)
