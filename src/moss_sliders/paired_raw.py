"""Standalone inference weights for the signed paired MOSS adapter (joint2, or archived cycle28)."""
import hashlib
import json
from pathlib import Path
import re
from shutil import copyfile
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from . import MODEL_ID, MODEL_REVISION


def _module(profile):
    from .paired_joint2 import module_for
    return module_for(profile)


def raw_profile(fmt):
    """The paired profile a RAW format was written with, or None for another format."""
    from . import paired, paired_joint2
    return {module.RAW: module.PROFILE for module in (paired_joint2, paired)}.get(fmt)


def save_raw(slider, directory, training, step, *, receipt=None):
    """Serialize the live adapter. Only the delivery boundary fits a correction."""
    from . import paired
    if (isinstance(training, dict) and "export_policy" in training) != (receipt is not None):
        raise ValueError("MOSS paired delivery requires a matching export receipt")
    module = _module(getattr(slider, "profile", paired.PROFILE))
    PG_VERSION, RAW, geometry = module.PG_VERSION, module.RAW, module.architecture.geometry
    directory = Path(directory)
    state = {k: v.detach().cpu().contiguous() for k, v in slider.state_dict().items()}
    if any(t.dtype != torch.float32 or not t.isfinite().all() for t in state.values()):
        raise ValueError("RAW adapter requires finite FP32 tensors")
    manifest = {"format": RAW, "base_model": MODEL_ID, "revision": MODEL_REVISION,
                    "targets": slider.names, "geometry": geometry(), "response_layout": "BCHW",
                    "pg_version": PG_VERSION, "completed_steps": step, "training": training}
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent) as folder:
        stage = Path(folder) / "adapter"
        stage.mkdir()
        weights = stage / "adapter.safetensors"
        save_file(state, str(weights), metadata={"format": RAW, "moss": json.dumps(manifest, allow_nan=False)})
        with weights.open("rb") as stream:
            manifest["adapter_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        (stage / "slider.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
        if receipt is not None:
            from particle_sliders.export_v2 import write_receipt
            write_receipt(weights, receipt)
            _verify_delivery(weights, manifest)
        if directory.exists():
            raise FileExistsError(directory)
        stage.rename(directory)


def _verify_delivery(weights, manifest):
    from particle_sliders.export_v2 import EXPORT_V2, verify_receipt
    proof = verify_receipt(weights)
    training = manifest["training"]
    step = proof.get("completed_steps")
    digest = proof.get("checkpoint_sha256")
    if (not isinstance(training, dict) or training.get("export_policy") != EXPORT_V2
            or type(step) is not int or step < 1 or step != manifest["completed_steps"]
            or not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None
            or digest != training.get("checkpoint_sha256")
            or proof["report"] != training.get("calibration")):
        raise ValueError("MOSS Export V2 receipt differs from the fitted checkpoint")
    return proof


def _save_joint2_checkpoint(run, root, policy):
    """Publish the FULL and its delivery policy together, keeping the HNDL writer intact."""
    from .gan import save_checkpoint
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root, prefix=".pending-joint2-") as pending:
        stage = save_checkpoint(run, pending)
        header = stage / "checkpoint.json"
        metadata = json.loads(header.read_text())
        metadata["export_policy"] = policy
        header.write_text(json.dumps(metadata, indent=2) + "\n")
        destination = root / stage.name
        if destination.exists():
            raise FileExistsError(destination)
        return stage.rename(destination)


def train_to_budget(run, output, recipe, *, resume=None, checkpoint_every=32):
    """Run the native fit, checkpoint it exactly and export one serving adapter.

    The paired.py and paired_joint2.py files define checkpoint-hashed classes.
    Leave their legacy training entry points untouched for historical cohorts.
    """
    from . import paired_joint2
    from .gan import restore_checkpoint
    module = _module(recipe["profile"])
    if module is not paired_joint2:
        return module.train_to_budget(run, output, recipe, resume=resume, checkpoint_every=checkpoint_every)

    from particle_sliders.export_v2 import EXPORT_V2, RAW, export_weights
    policy = EXPORT_V2
    if resume is not None:
        checkpoint = Path(resume)
        policy = json.loads((checkpoint / "checkpoint.json").read_text()).get("export_policy", RAW)
        provenance = checkpoint.parent.parent / "run.json"
        if checkpoint.parent.name == "checkpoints" and provenance.is_file():
            if json.loads(provenance.read_text()).get("export_policy", RAW) != policy:
                raise ValueError("MOSS run and checkpoint export policies differ")
        if policy == RAW:
            return module.train_to_budget(run, output, recipe, resume=resume, checkpoint_every=checkpoint_every)
        if policy != EXPORT_V2:
            raise ValueError("Unknown MOSS checkpoint export policy")
    if type(checkpoint_every) is not int or checkpoint_every < 1:
        raise ValueError("checkpoint_every must be positive")
    if resume is not None:
        restore_checkpoint(run, checkpoint)
    start = run.game.completed_steps
    if start > recipe["steps"]:
        raise ValueError("Checkpoint already exceeds the requested training budget")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    provenance = dict(recipe=recipe, resumed_from=str(resume) if resume else None,
                      initial_completed_steps=start, export_policy=policy)
    (output / "run.json").write_text(json.dumps(provenance, indent=2) + "\n")
    if start == recipe["steps"] and resume is None:
        checkpoint = _save_joint2_checkpoint(run, output / "checkpoints", policy)
    with (output / "metrics.jsonl").open("x") as metrics:
        while run.game.completed_steps < recipe["steps"]:
            line = json.dumps(run.step(), allow_nan=False)
            print(line, flush=True)
            print(line, file=metrics, flush=True)
            step = run.game.completed_steps
            if step % checkpoint_every == 0 or step == recipe["steps"]:
                checkpoint = _save_joint2_checkpoint(run, output / "checkpoints", policy)
    step = run.game.completed_steps
    digest = json.loads((checkpoint / "checkpoint.json").read_text())["sha256"]
    if start == step and resume is not None:
        # Reopening a completed fit reuses the original bytes. A failed first
        # export has no committed adapter and can be retried from pristine FULL.
        source = checkpoint.parent.parent / "adapter"
        if source.is_dir():
            manifest, _ = read_raw(source)
            if manifest["completed_steps"] == step:
                if (manifest["training"].get("checkpoint_sha256") != digest
                        or manifest["training"].get("recipe") != recipe):
                    raise ValueError("MOSS completed export differs from resume checkpoint or recipe")
                with TemporaryDirectory(dir=output) as parent:
                    stage = Path(parent) / "adapter"
                    stage.mkdir()
                    for name in ("adapter.safetensors", "slider.json", "adapter.safetensors.export-v2.json"):
                        copyfile(source / name, stage / name)
                    read_raw(stage)
                    stage.rename(output / "adapter")
                return
    # Both signs and every trajectory position come from ONE prompt triplet.
    # Keeping them together disallows a spurious held-out validation score.
    with export_weights(run.game, adapter=run.slider, policy=policy,
                        groups=[0] * len(run.game.rows)) as proof:
        save_raw(run.slider, output / "adapter",
                 dict(recipe=recipe, export_policy=policy, checkpoint_sha256=digest,
                      calibration=proof["report"]), step,
                 receipt=dict(proof, checkpoint_sha256=digest, completed_steps=step))


def read_raw(path):
    path = Path(path)
    weights = path / "adapter.safetensors" if path.is_dir() else path
    with safe_open(str(weights), framework="pt") as archive:
        header = archive.metadata() or {}
    manifest = json.loads(header.get("moss", "{}"))
    profile = raw_profile(header.get("format"))
    if profile is None:
        raise ValueError("Unexpected MOSS paired RAW identity")
    module = _module(profile)
    RAW, recipe = module.RAW, module.architecture
    if ((header.get("format"), manifest.get("format"), manifest.get("base_model"), manifest.get("revision"),
         manifest.get("response_layout")) != (RAW, RAW, MODEL_ID, MODEL_REVISION, "BCHW")
            or manifest.get("pg_version") not in recipe.PG_RAW_VERSIONS
            or manifest.get("geometry") != recipe.geometry(pg_version=manifest["pg_version"])):
        raise ValueError("Unexpected MOSS paired RAW identity")
    if path.is_dir():
        sidecar = json.loads((path / "slider.json").read_text())
        with weights.open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        if sidecar != manifest | {"adapter_sha256": checksum}:
            raise ValueError("MOSS paired RAW sidecar or checksum mismatch")
        if isinstance(manifest.get("training"), dict) and "export_policy" in manifest["training"]:
            _verify_delivery(weights, manifest)
    return manifest, load_file(str(weights))


def load_teacher(transformer, path, *, expected_sha256):
    """Load the calibrated native parent for a new standalone distillation."""
    path = Path(path)
    weights = path / "adapter.safetensors" if path.is_dir() else path
    manifest, state = read_raw(path)
    if _verify_delivery(weights, manifest)["sha256"] != expected_sha256:
        raise ValueError("MOSS distillation teacher checksum differs")
    return _attach(transformer, manifest, state)


def load_raw(transformer, path):
    manifest, state = read_raw(path)
    return _attach(transformer, manifest, state)


def _attach(transformer, manifest, state):
    slider = _module(raw_profile(manifest["format"])).PairedSlider(transformer)
    expected = slider.state_dict()
    if (manifest.get("targets") != slider.names or expected.keys() != state.keys()
            or any(t.shape != expected[k].shape or t.dtype != torch.float32 or not t.isfinite().all()
                   for k, t in state.items())):
        raise ValueError("MOSS paired RAW weights differ from the native model or contain invalid values")
    slider.load_state_dict(state, strict=True)
    return slider.attach()
