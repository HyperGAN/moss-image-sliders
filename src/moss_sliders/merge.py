"""Exact signed sums of MOSS attention LoRAs in one portable native file."""
import hashlib
import json
import math
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from . import MODEL_ID, MODEL_REVISION
from .artifacts import V1, V2
from .lora import TARGET, Slider

FORMAT = "moss-image-sliders-merge-v1"


def _read(path):
    path = Path(path)
    with safe_open(str(path), framework="pt", device="cpu") as archive:
        header = archive.metadata() or {}
    fmt = header.get("format")
    if fmt not in (FORMAT, V1, V2):
        raise ValueError("Expected a portable MOSS adapter or single-file merge")
    sidecar = path.with_name("slider.json")
    if fmt in (V1, V2) and path.name == "adapter.safetensors" and sidecar.is_file():
        manifest = json.loads(sidecar.read_text())
        if fmt == V2:
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != manifest["adapter_sha256"]:
                    raise ValueError("MOSS adapter checksum mismatch")
    elif "moss" in header:
        manifest = json.loads(header["moss"])
    else:
        raise ValueError("This historical MOSS checkpoint needs its adjacent slider.json")
    if fmt == V2:
        config = manifest.get("core_config", {})
        if (manifest.get("objective") not in {"engine_gan_only", "pg09_gan_only"}
                or manifest.get("preset") != "bispf_optimized"
                or config.get("generator_arm") != "adapter_gan"
                or config.get("backend", {}).get("family") != "moss"):
            raise ValueError("Unexpected MOSS adapter-GAN objective")
    if (manifest.get("format"), manifest.get("base_model"), manifest.get("revision")) != (
        fmt, MODEL_ID, MODEL_REVISION
    ):
        raise ValueError("MOSS model, revision or format mismatch")
    rank, alpha, names = manifest["rank"], manifest["alpha"], manifest["targets"]
    if type(rank) is not int or rank < 1 or type(alpha) not in (float, int) or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("Invalid MOSS rank or alpha")
    if not isinstance(names, list) or not names or any(not isinstance(n, str) or not TARGET.fullmatch(n) for n in names) or names != sorted(set(names)):
        raise ValueError("Invalid MOSS projection list")
    weights = load_file(str(path))
    expected_keys = {f"residuals.{i}.{direction}.weight" for i in range(len(names)) for direction in ("up", "down")}
    if set(weights) != expected_keys:
        raise ValueError("Incomplete MOSS projection weights")
    for i in range(len(names)):
        down, up = (weights[f"residuals.{i}.{name}.weight"] for name in ("down", "up"))
        if (down.ndim != 2 or up.ndim != 2 or min(*down.shape, *up.shape) <= 0
                or down.shape[0] != rank or up.shape[1] != rank
                or any(t.dtype != torch.float32 or not torch.isfinite(t).all() for t in (down, up))):
            raise ValueError("Invalid MOSS projection pair")
    return manifest, weights


def export_portable(source, destination):
    """Embed the verified native manifest in a standalone inference file."""
    from tempfile import TemporaryDirectory
    destination = Path(destination)
    if destination.suffix != ".safetensors":
        raise ValueError("Expected a .safetensors destination")
    with safe_open(str(source), framework="pt", device="cpu") as archive:
        fmt = (archive.metadata() or {}).get("format")
    if fmt in ("moss-image-joint2-raw-v1", "moss-image-cycle28-raw-v1"):
        from .paired_raw import read_raw
        from shutil import copyfile
        source = Path(source)
        # Verify the native sidecar when supplied. The RAW already embeds its manifest.
        read_raw(source.parent if source.name == "adapter.safetensors" and source.with_name("slider.json").is_file() else source)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=destination.parent) as folder:
            candidate = Path(folder) / "portable.safetensors"
            copyfile(source, candidate)
            destination.hardlink_to(candidate)
        return
    manifest, weights = _read(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as folder:
        candidate = Path(folder) / "portable.safetensors"
        save_file(weights, str(candidate), metadata={"format": manifest["format"],
                  "moss": json.dumps(manifest, allow_nan=False)})
        actual, tensors = _read(candidate)
        if actual != manifest or any(not torch.equal(value, tensors[key]) for key, value in weights.items()):
            raise ValueError("MOSS adapter tensor or manifest round-trip failed")
        destination.hardlink_to(candidate)


def load_merged(transformer, path):
    manifest, state = _read(path)
    modules = dict(transformer.named_modules())
    for i, name in enumerate(manifest["targets"]):
        base = modules.get(name)
        if (not isinstance(base, torch.nn.Linear)
                or state[f"residuals.{i}.down.weight"].shape[1] != base.in_features
                or state[f"residuals.{i}.up.weight"].shape[0] != base.out_features):
            raise ValueError("MOSS projection differs from the frozen model")
    slider = Slider(transformer, manifest["rank"], manifest["alpha"], manifest["targets"])
    try:
        slider.load_state_dict(state, strict=True)
    except Exception:
        slider.detach()
        raise
    return slider


def merge(request):
    """Concatenate down factors and signed, alpha-corrected up factors in the same order."""
    sources = request["sources"]
    if request["model"] != "moss-image" or len(sources) < 2:
        raise ValueError("Select at least two MOSS image sliders")
    parts, targets, total_rank = [], None, 0
    for source in sources:
        manifest, state = _read(source["path"])
        if targets is None:
            targets = manifest["targets"]
        if targets != manifest["targets"]:
            raise ValueError("MOSS source target sets differ")
        weight = float(source["weight"])
        if not math.isfinite(weight):
            raise ValueError("Invalid MOSS strength")
        parts.append((state, weight * manifest["alpha"] / manifest["rank"]))
        total_rank += manifest["rank"]
    joined = {}
    reference = []
    generator = torch.Generator().manual_seed(729)
    for i in range(len(targets)):
        down, up = (f"residuals.{i}.{kind}.weight" for kind in ("down", "up"))
        joined[down] = torch.cat([s[down] for s, _ in parts], dim=0)
        joined[up] = torch.cat([s[up] * scale for s, scale in parts], dim=1)
        x = torch.randn((4, joined[down].shape[1]), generator=generator)
        contributions = [((x @ s[down].T) @ s[up].T) * scale for s, scale in parts]
        reference.append((x, contributions))
    merged = dict(format=FORMAT, base_model=MODEL_ID, revision=MODEL_REVISION,
                  targets=targets, rank=total_rank, alpha=total_rank)
    save_file(joined, request["output"], metadata={"format": FORMAT, "moss": json.dumps(merged)})
    _, exported = _read(request["output"])
    error = torch.zeros(1 + len(parts), dtype=torch.float64)
    energy = torch.zeros_like(error)
    for i, (x, contributions) in enumerate(reference):
        down, up = (f"residuals.{i}.{kind}.weight" for kind in ("down", "up"))
        features = x @ exported[down].T
        predictions = [features @ exported[up].T]
        offset = 0
        for state, _ in parts:
            end = offset + state[down].shape[0]
            predictions.append(features[:, offset:end] @ exported[up][:, offset:end].T)
            offset = end
        for k, (truth, prediction) in enumerate(zip([sum(contributions), *contributions], predictions)):
            torch.testing.assert_close(prediction, truth, atol=1e-5, rtol=1e-4)
            error[k] += (truth.double() - prediction.double()).square().sum()
            energy[k] += truth.double().square().sum()
    scores = (1. - error / energy.clamp_min(torch.finfo(torch.float64).tiny)).tolist()
    return {"method": "exact_lora_concatenation", "scores": {
        "ensemble_retention": scores[0], "block_retention": scores[1:],
        "projections": len(targets), "rank": total_rank, "probe_rows": 4,
    }}
