"""Standalone inference weights for the signed cycle28 MOSS adapter."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from . import MODEL_ID, MODEL_REVISION


def save_raw(slider, directory, training, step):
    from particle_sliders.anima_v2 import geometry

    from .paired import PG_VERSION, RAW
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
        if directory.exists():
            raise FileExistsError(directory)
        stage.rename(directory)


def read_raw(path):
    from particle_sliders.anima_v2 import PG_RAW_VERSIONS, geometry

    from .paired import RAW
    path = Path(path)
    weights = path / "adapter.safetensors" if path.is_dir() else path
    with safe_open(str(weights), framework="pt") as archive:
        header = archive.metadata() or {}
    manifest = json.loads(header.get("moss", "{}"))
    if ((header.get("format"), manifest.get("format"), manifest.get("base_model"), manifest.get("revision"),
         manifest.get("response_layout")) != (RAW, RAW, MODEL_ID, MODEL_REVISION, "BCHW")
            or manifest.get("pg_version") not in PG_RAW_VERSIONS
            or manifest.get("geometry") != geometry()):
        raise ValueError("Unexpected MOSS cycle28 RAW identity")
    if path.is_dir():
        sidecar = json.loads((path / "slider.json").read_text())
        with weights.open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        if sidecar != manifest | {"adapter_sha256": checksum}:
            raise ValueError("MOSS cycle28 RAW sidecar or checksum mismatch")
    return manifest, load_file(str(weights))


def load_raw(transformer, path):
    from .paired import PairedSlider
    manifest, state = read_raw(path)
    slider = PairedSlider(transformer)
    expected = slider.state_dict()
    if (manifest.get("targets") != slider.names or expected.keys() != state.keys()
            or any(t.shape != expected[k].shape or t.dtype != torch.float32 or not t.isfinite().all()
                   for k, t in state.items())):
        raise ValueError("MOSS cycle28 RAW weights differ from the native model or contain invalid values")
    slider.load_state_dict(state, strict=True)
    return slider.attach()
