import json

import pytest
import torch
from safetensors.torch import load_file

from moss_sliders.artifacts import load_slider, save_slider
from moss_sliders.execution import build_training, validate_training
from moss_sliders.lora import Slider
from moss_sliders.merge import export_portable
from moss_sliders.paired import PG_VERSION, RAW, train_to_budget
from moss_sliders.paired_smoke import smoke
from moss_sliders.smoke import tiny_model


def test_fresh_cpu_update_resume_and_portable_signed_reload():
    result = smoke(2)
    assert result["targets"] == 8 and result["full_replay"]
    assert result["runtime"]["pg_version"] == PG_VERSION
    assert result["raw_reload_scales"] == [-1, 0, 1]


def test_native_profile_condition_axes_and_checkpoint_identity(tmp_path):
    config = validate_training({"dummy": True, "neutral": "studio", "positive": "sun", "negative": "moon",
                                    "resolution": 32, "rollout_steps": 2, "steps": 1}, fixture=True)
    assert config["profile"] == "anima-2b-v2" and config["rank"] == 16
    run = build_training(config, fixture=True)
    try:
        assert run.game.network.particles is run.slider.particles
        for condition, row in zip(run.game.conditions, run.game.rows):
            target, neutral = condition.chunk(2)
            assert torch.equal(target.reshape_as(row.target), row.target)
            assert torch.equal(neutral.reshape_as(row.neutral), row.neutral)
        train_to_budget(run, tmp_path / "fit", dict(config, dummy=True))
        assert all(b.up.weight.count_nonzero() > 0 for b in run.slider.branches)
        folder = tmp_path / "fit" / "adapter"
        manifest = json.loads((folder / "slider.json").read_text())
        assert manifest["format"] == RAW and manifest["response_layout"] == "BCHW"
        checkpoint = json.loads((tmp_path / "fit/checkpoints/step-000001/checkpoint.json").read_text())
        assert checkpoint["pg_version"] == PG_VERSION
        weights = folder / "adapter.safetensors"
        portable = tmp_path / "delivery.safetensors"
        export_portable(weights, portable)
        assert portable.read_bytes() == weights.read_bytes()
        assert load_file(str(portable))["particles"].shape == (256, 4)
        manifest["adapter_sha256"] = "0" * 64
        (folder / "slider.json").write_text(json.dumps(manifest))
        fresh = tiny_model()
        with pytest.raises(ValueError, match="checksum"):
            load_slider(fresh, folder)
        assert not any(getattr(m, "_moss_slider_attached", False) for m in fresh.modules())
    finally:
        run.slider.detach()


def test_legacy_lora_raw_still_loads(tmp_path):
    torch.manual_seed(17)
    model = tiny_model()
    old = Slider(model, rank=2)
    folder = tmp_path / "v1"
    try:
        with torch.no_grad():
            for pair in old.residuals:
                pair.up.weight.normal_()
        save_slider(old, folder)
        expected = old.state_dict()
    finally:
        old.detach()
    restored = load_slider(model, folder)
    try:
        assert isinstance(restored, Slider)
        for name, value in restored.state_dict().items():
            assert torch.equal(expected[name], value)
    finally:
        restored.detach()
