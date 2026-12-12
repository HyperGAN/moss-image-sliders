import json
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

if version("particle-sliders-core") == "0.15.1":
    pytest.skip("requires the current paired core runtime", allow_module_level=True)

from moss_sliders.artifacts import load_slider, save_slider
from moss_sliders.execution import build_training, validate_training
from moss_sliders.gan import restore_checkpoint, save_checkpoint
from moss_sliders.lora import Slider
from moss_sliders.merge import export_portable
from moss_sliders import paired as cycle28, paired_joint2
from moss_sliders.paired_joint2 import PG_VERSION, PROFILE, RAW, PairedSlider, train_to_budget
from moss_sliders.paired_raw import save_raw
from moss_sliders.paired_smoke import smoke
from moss_sliders.smoke import tiny_model


def test_fresh_cpu_update_resume_and_portable_signed_reload():
    result = smoke(2)
    assert result["targets"] == 8 and result["full_replay"]
    assert result["runtime"]["pg_version"] == PG_VERSION
    assert result["raw_reload_scales"] == [-1, 0, 1]


CYCLE28_PROFILE = cycle28.PROFILE


@pytest.mark.parametrize("module, stamp", [(paired_joint2, PG_VERSION), (cycle28, PG_VERSION),
                                           (paired_joint2, "0.17.0"), (cycle28, "0.17.0"),
                                           (cycle28, "0.16.2")])
def test_paired_raw_loads_current_and_previous_release(tmp_path, module, stamp):
    model = tiny_model()
    slider = module.PairedSlider(model)
    folder = tmp_path / "adapter"
    save_raw(slider, folder, {}, 0)
    weights = folder / "adapter.safetensors"
    manifest = json.loads((folder / "slider.json").read_text())
    assert manifest["format"] == module.RAW and manifest["geometry"]["formulation"] == module.PROFILE
    if stamp != PG_VERSION:
        with safe_open(weights, framework="pt") as archive:
            metadata = archive.metadata()
        saved = json.loads(metadata["moss"])
        saved["pg_version"] = stamp
        saved["geometry"]["preset"] = "unified_v17"
        metadata["moss"] = json.dumps(saved)
        save_file(load_file(weights), weights, metadata=metadata)
        saved["adapter_sha256"] = sha256(weights.read_bytes()).hexdigest()
        (folder / "slider.json").write_text(json.dumps(saved))

    restored = load_slider(model, folder)
    try:
        assert type(restored) is module.PairedSlider
        for key, value in slider.state_dict().items():
            torch.testing.assert_close(restored.state_dict()[key], value, rtol=0, atol=0)
    finally:
        restored.detach()


def test_fresh_slider_routes_every_branch_through_one_shared_net():
    from particle_sliders.joint2 import SharedNetBranch

    slider = PairedSlider(tiny_model())
    assert slider.profile == PROFILE and slider.particles.shape == (256, 4)
    assert all(isinstance(branch, SharedNetBranch) for branch in slider.branches)
    assert {id(branch.net) for branch in slider.branches} == {id(slider.net)}
    assert sum(key.startswith("net.") for key in slider.state_dict()) == len(list(slider.net.state_dict()))


def test_native_profile_condition_axes_and_checkpoint_identity(tmp_path):
    config = validate_training({"dummy": True, "neutral": "studio", "positive": "sun", "negative": "moon",
                                    "resolution": 32, "rollout_steps": 2, "steps": 1}, fixture=True)
    assert config["profile"] == "particle-joint2-r16-v1" and config["rank"] == 16
    run = build_training(config, fixture=True)
    try:
        assert run.game.network.particles is run.slider.particles
        assert type(run.game.critic).__name__ == "JointComparatorCritic"
        assert type(run.game).__name__ == "Joint2Game"
        assert run.game.signature["formulation"]["formulation"] == "particle-joint2-r16-v1"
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


def test_explicit_cycle28_profile_rebuilds_and_resumes_the_archived_game(tmp_path):
    config = validate_training({"dummy": True, "neutral": "studio", "positive": "sun", "negative": "moon",
                                "resolution": 32, "rollout_steps": 2, "steps": 1,
                                "profile": CYCLE28_PROFILE}, fixture=True)
    run = build_training(config, fixture=True)
    try:
        assert type(run.slider) is cycle28.PairedSlider and not hasattr(run.slider, "net")
        assert type(run.game).__name__ == "AnimaV2Game"
        assert type(run.game.critic).__name__ == "PairedFormCritic"
        run.step()
        checkpoint = save_checkpoint(run, tmp_path / "checkpoints")
    finally:
        run.slider.detach()
    resumed = build_training(config, fixture=True)
    try:
        assert restore_checkpoint(resumed, checkpoint) == 1
    finally:
        resumed.slider.detach()


def test_archived_cycle28_module_stays_byte_identical():
    # Archived checkpoints record the sha256 of the file that defines their slider.
    assert sha256(Path(cycle28.__file__).read_bytes()).hexdigest() == (
        "5d1ff94ed394dcde3a25a5cb31af0c34de58ce7ddffae68b8fa512952f37b356")
