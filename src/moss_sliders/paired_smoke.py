"""Exercise an update, replay, and portable reload on the tiny real MOSS class."""
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from .artifacts import load_slider
from .execution import build_training
from .gan import restore_checkpoint, save_checkpoint
from .paired_joint2 import validate, verify_runtime
from .paired_raw import save_raw
from .smoke import tiny_model


def smoke(steps):
    cfg = validate({"neutral": "portrait", "positive": "sunlight", "negative": "moonlight",
                        "steps": steps, "resolution": 32, "rollout_steps": 2}, fixture=True)
    run = build_training(cfg, fixture=True, device="cpu")
    base = run.backend.transformer
    row = run.game.rows[0]
    try:
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            for _ in range(steps - 1):
                run.step()
            checkpoint = save_checkpoint(run, folder / "checkpoints")
            metric = run.step()
            restore_checkpoint(run, checkpoint)
            if metric != run.step():
                raise AssertionError("Replayed update differs")
            save_raw(run.slider, folder / "raw", {"recipe": cfg, "fixture": True}, steps)
            with torch.no_grad():
                expected = [run.backend.velocity(row.row.neutral, row.row.latent, row.row.timestep,
                                                 scale=scale) for scale in (-1, 0, 1)]
            model = tiny_model()
            model.load_state_dict(base.state_dict())
            restored = load_slider(model, folder / "raw" / "adapter.safetensors")
            try:
                for scale, reference in zip((-1, 0, 1), expected):
                    with torch.no_grad(), restored.at(scale):
                        actual = model(row.row.latent, row.row.timestep, *row.row.neutral).sample
                    if not torch.equal(reference, actual):
                        raise AssertionError("Signed native response changed across RAW reload")
                if torch.equal(expected[0], expected[1]) or torch.equal(expected[1], expected[2]):
                    raise AssertionError("The fitted signed adapter produced no change")
                return {"runtime": verify_runtime(), "steps": steps, "targets": len(restored.names),
                            "qualification": "tiny native CPU", "full_replay": True, "raw_reload_scales": [-1, 0, 1],
                            "last_metric": metric}
            finally:
                restored.detach()
    finally:
        run.slider.detach()
