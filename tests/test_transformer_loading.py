"""Exercise the native DiT loader with a local, sharded MOSS checkpoint."""
import sys
from types import SimpleNamespace

import torch

from moss_sliders import backend
from moss_sliders.smoke import tiny_model


def test_native_transformer_loads_its_safetensors_shards(tmp_path, monkeypatch):
    source = tiny_model().to(dtype=torch.bfloat16)
    directory = tmp_path / "transformer"
    source.save_pretrained(directory, max_shard_size="40KB", safe_serialization=True)
    assert list(directory.glob("*.safetensors.index.json"))
    monkeypatch.setattr(backend, "MODEL_ID", str(tmp_path))
    # Device placement is the only GPU operation in the public DiT loader.
    # Limit the fixture to CPU while keeping the actual model loader untouched.
    monkeypatch.setattr(backend, "torch", SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: True), bfloat16=torch.bfloat16))
    place = type(source).to
    def cpu_placement(model, device, *args, **kwargs):
        if device == "cuda:0":
            device = "cpu"
        return place(model, device, *args, **kwargs)
    monkeypatch.setattr(type(source), "to", cpu_placement)

    # Observe real calls, including aliases already imported by dependencies.
    affected = {"load_checkpoint_in_model", "load_checkpoint_and_dispatch"}
    calls = []
    def observe(frame, event, arg):
        if event == "call" and frame.f_code.co_name in affected:
            module = frame.f_globals.get("__name__", "")
            if module.startswith("accelerate."):
                calls.append((module, frame.f_code.co_name))

    previous = sys.getprofile()
    sys.setprofile(observe)
    try:
        restored = backend.load_transformer(local_files_only=True)
    finally:
        sys.setprofile(previous)

    assert not calls
    expected = source.state_dict()
    actual = restored.state_dict()
    assert set(expected) == set(actual)
    assert all(torch.equal(actual[name], tensor) for name, tensor in expected.items())
