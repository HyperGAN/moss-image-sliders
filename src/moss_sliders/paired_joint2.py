"""The joint2 winner on native MOSS attention with paired adversarial velocity supervision.

Fresh training uses ``particle-joint2-r16-v1``: shared-net rank-16 branches
with one width-384 mixing net and the 256 x 4 bank, the joint2 comparator
critic and ``Joint2Game``. The cycle28 module ``paired.py`` stays
byte-identical: archived checkpoints record the sha256 of the file that
defines their slider, so ``anima-2b-v2`` runs keep resuming through it.
"""
import json
from dataclasses import replace
from hashlib import sha256
from importlib.metadata import version

import torch
from particle_sliders import joint2 as architecture
from particle_sliders.joint2_game import Joint2Game
from particle_sliders.backends import ResponseRow
from particle_sliders.routed_mixer import Mixer
from torch import nn

from . import MODEL_ID, MODEL_REVISION
from . import paired as cycle28
from .gan import GanRun
from .lora import TARGET
from .response_binding import MossResponseAdapter
from .training import sample_training_state

PROFILE = architecture.PROFILE
RAW = "moss-image-joint2-raw-v1"
PG_VERSION = architecture.PG_VERSION
HORIZON = cycle28.HORIZON
# Same schedule and rates as the cycle28 recipe; only the formulation moves.
DEFAULTS = cycle28.DEFAULTS | {"profile": PROFILE, "pg_version": PG_VERSION, "preset": architecture.PRESET}
train_to_budget = cycle28.train_to_budget


def module_for(profile):
    """The module that trains and loads one paired profile."""
    import sys
    modules = {PROFILE: sys.modules[__name__], cycle28.PROFILE: cycle28}
    if profile not in modules:
        raise ValueError(f"Unknown MOSS paired profile {profile!r}")
    return modules[profile]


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


class PairedSlider(cycle28.PairedSlider):
    """The single bank, shared mixing net and joint2 branches owned by a signed MOSS adapter."""
    profile = PROFILE

    def __init__(self, transformer):
        nn.Module.__init__(self)
        modules = dict(transformer.named_modules())
        self.names = sorted(n for n, m in modules.items() if TARGET.fullmatch(n) and isinstance(m, nn.Linear))
        expected = {f"layers.{i}.proj.{p}" for i in range(len(transformer.layers)) for p in "qkvo"}
        if not expected or set(self.names) != expected:
            raise ValueError("Expected native Q/K/V/O projections on every MOSS layer")
        self._targets = [modules[name] for name in self.names]
        if any(getattr(m, "_moss_slider_attached", False) for m in self._targets):
            raise ValueError("A slider is already attached")
        self.particles = architecture.shared_particles(device=transformer.device)
        # One shared mixing net for every branch, owned and saved here once.
        self.net = architecture.shared_net(device=transformer.device)
        self.branches = nn.ModuleList([architecture.SharedNetBranch(m.in_features, m.out_features, self.net)
                                       for m in self._targets]).to(transformer.device)
        self.mixer = Mixer(transformer)
        self._checkpointed_blocks = []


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
            # The velocity field carries no memory channel: joint2 uses its plain comparator.
            critic = architecture.JointComparatorCritic(model.config.latent_channels, channel_axis=1).to(device)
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
            game = Joint2Game(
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
