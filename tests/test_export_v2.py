"""Offline tests of the Joint2 delivery boundary on tiny native MOSS blocks."""
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

if version("particle-sliders-core") == "0.15.1":
    pytest.skip("archived HNDL runtime", allow_module_level=True)

from particle_sliders.export_v2 import EXPORT_V2, verify_receipt
from moss_sliders import paired_raw
from moss_sliders.execution import build_training, main, validate_training
from moss_sliders.gan import restore_checkpoint, save_checkpoint
from moss_sliders.smoke import tiny_model


def recipe():
    return validate_training(dict(dummy=True, neutral="studio", positive="sun", negative="moon",
                                  resolution=32, rollout_steps=2, steps=1), fixture=True)


def test_current_wheel_preserves_all_archived_hndl_sources():
    from moss_sliders.scoped.baseline import ORIGINAL_SOURCES
    from moss_sliders.scoped.util import source_record
    root = Path(paired_raw.__file__).parent
    for name, expected in ORIGINAL_SOURCES.items():
        assert source_record(root / name) == expected, name


def test_failed_checkpoint_policy_write_never_publishes_an_unmarked_full(tmp_path, monkeypatch):
    run = build_training(recipe(), fixture=True)
    try:
        run.step()
        write = Path.write_text

        def interrupt(path, data, *args, **kwargs):
            if path.name == "checkpoint.json" and "export_policy" in json.loads(data):
                raise OSError("header failure")
            return write(path, data, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(Path, "write_text", interrupt)
            with pytest.raises(OSError, match="header failure"):
                paired_raw._save_joint2_checkpoint(run, tmp_path, EXPORT_V2)
        assert not list(tmp_path.iterdir())
        saved = paired_raw._save_joint2_checkpoint(run, tmp_path, EXPORT_V2)
        assert json.loads((saved / "checkpoint.json").read_text())["export_policy"] == EXPORT_V2
        with pytest.raises(FileExistsError):
            paired_raw._save_joint2_checkpoint(run, tmp_path, EXPORT_V2)
        assert list(tmp_path.iterdir()) == [saved]
        assert restore_checkpoint(run, saved) == 1
    finally:
        run.slider.detach()


def test_intermediate_full_replays_the_same_training_and_export(tmp_path):
    cfg = dict(recipe(), steps=2)
    original = tmp_path / "original"
    resumed = tmp_path / "resumed"
    for output, source in ((original, None), (resumed, original / "checkpoints/step-000001")):
        run = build_training(cfg, fixture=True)
        try:
            paired_raw.train_to_budget(run, output, cfg, resume=source, checkpoint_every=1)
        finally:
            run.slider.detach()
    assert resumed.joinpath("metrics.jsonl").read_text().splitlines() == (
        original.joinpath("metrics.jsonl").read_text().splitlines()[1:])
    left, right = [path / "adapter/adapter.safetensors" for path in (original, resumed)]
    assert verify_receipt(left)["report"] == verify_receipt(right)["report"]
    expected = load_file(left)
    assert all(torch.equal(t, expected[k]) for k, t in load_file(right).items())


def test_worker_delivers_one_calibration_and_reuses_completed_export(tmp_path, monkeypatch):
    cfg = recipe()
    config = tmp_path / "recipe.json"
    config.write_text(json.dumps(dict(cfg, dummy=True)))
    command = ["--fixture", "--config", str(config), "--output"]
    main([*command, str(tmp_path / "job")])
    training = tmp_path / "job/training"
    checkpoint = training / "checkpoints/step-000001"
    folder = training / "adapter"
    raw = folder / "adapter.safetensors"
    proof = verify_receipt(raw)
    assert proof["policy"] == EXPORT_V2 and proof["status"] == "calibrated"
    assert proof["checkpoint_sha256"] == sha256((checkpoint / "training.pt").read_bytes()).hexdigest()
    assert proof["report"]["num_groups"] == 1
    assert proof["report"]["num_examples"] == 4
    assert proof["report"]["cv_relative_mse"] is None
    assert proof["validation_groups"] == 0
    assert json.loads((training / "run.json").read_text())["export_policy"] == EXPORT_V2
    assert json.loads((checkpoint / "checkpoint.json").read_text())["export_policy"] == EXPORT_V2
    manifest, tensors = paired_raw.read_raw(folder)
    assert manifest["training"]["calibration"] == proof["report"]

    # FULL still contains the exact fitted weights. Only up factors can differ.
    run = build_training(cfg, fixture=True)
    try:
        assert restore_checkpoint(run, checkpoint) == 1
        changed = [k for k, v in run.slider.state_dict().items() if not torch.equal(v, tensors[k])]
        assert changed and all(k.endswith(".up.weight") for k in changed)
        model = tiny_model()
        model.load_state_dict(run.backend.transformer.state_dict())
        row = run.game.rows[0]
    finally:
        run.slider.detach()
    with pytest.raises(ValueError, match="checksum"):
        paired_raw.load_teacher(model, raw, expected_sha256="0" * 64)
    teacher = paired_raw.load_teacher(model, folder, expected_sha256=proof["sha256"])
    try:
        assert all(torch.equal(v, tensors[k]) for k, v in teacher.state_dict().items())
        with torch.no_grad(), teacher.at(0):
            off = model(row.row.latent, row.row.timestep, *row.row.neutral).sample
        assert torch.equal(off, row.neutral)
    finally:
        teacher.detach()

    monkeypatch.setattr("particle_sliders.export_v2.export_weights",
                        lambda *a, **k: pytest.fail("completed delivery was recalibrated"))
    main([*command, str(tmp_path / "resumed"), "--resume", str(checkpoint)])
    copied = tmp_path / "resumed/training/adapter/adapter.safetensors"
    assert copied.read_bytes() == raw.read_bytes()
    assert verify_receipt(copied) == proof
    header = checkpoint / "checkpoint.json"
    identity = json.loads(header.read_text())
    del identity["export_policy"]
    header.write_text(json.dumps(identity))
    with pytest.raises(ValueError, match="policies differ"):
        main([*command, str(tmp_path / "downgraded"), "--resume", str(checkpoint)])
    sidecar = raw.with_name(raw.name + ".export-v2.json")
    sidecar.write_text(json.dumps(dict(proof, checkpoint_sha256="1" * 64)))
    with pytest.raises(ValueError, match="receipt"):
        paired_raw.read_raw(folder)


def test_legacy_full_retains_raw_and_the_new_writer_rolls_back(tmp_path, monkeypatch):
    cfg = recipe()
    run = build_training(cfg, fixture=True)
    try:
        run.step()
        original = {k: t.clone() for k, t in run.slider.state_dict().items()}
        old = save_checkpoint(run, tmp_path / "legacy")
        paired_raw.train_to_budget(run, tmp_path / "old", cfg, resume=old)
        file = tmp_path / "old/adapter/adapter.safetensors"
        assert not file.with_name(file.name + ".export-v2.json").exists()
        assert all(torch.equal(t, original[k]) for k, t in load_file(file).items())

        def fail(*args, **kwargs):
            assert (tmp_path / "fit/checkpoints/step-000001/training.pt").exists()
            assert any(not torch.equal(v, original[k]) for k, v in run.slider.state_dict().items())
            raise OSError("receipt failure")

        with monkeypatch.context() as patch:
            patch.setattr("particle_sliders.export_v2.write_receipt", fail)
            with pytest.raises(OSError, match="receipt failure"):
                paired_raw.train_to_budget(run, tmp_path / "fit", cfg)
        assert all(torch.equal(v, original[k]) for k, v in run.slider.state_dict().items())
        assert not (tmp_path / "fit/adapter").exists()
        paired_raw.train_to_budget(run, tmp_path / "retry", cfg,
                                   resume=tmp_path / "fit/checkpoints/step-000001")
        assert verify_receipt(tmp_path / "retry/adapter/adapter.safetensors")["completed_steps"] == 1
        assert all(torch.equal(v, original[k]) for k, v in run.slider.state_dict().items())
    finally:
        run.slider.detach()
