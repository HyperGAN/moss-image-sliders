import hashlib
from importlib.resources import files
import json

from moss_sliders import MODEL_REVISION


def test_measured_staged_box_includes_saved_particle_replay():
    from moss_sliders import paired

    catalog = json.loads(files("moss_sliders").joinpath("modal-boxes.json").read_text())
    assert catalog["schema"] == "particle-slider-modal-boxes-v1"
    model = "moss-image"
    profile = catalog["profiles"][model]
    work = profile["workload"]
    assert work["model_revision"] == MODEL_REVISION
    assert work["formulation"] == paired.PROFILE
    assert work["trainer"] == "moss-staged-pair"
    assert (work["size"], work["updates"], work["sampling_steps"]) == (512, 32, 20)
    assert work["sampling"]["adapter"] == "particle"
    assert work["sampling"]["pairs"] == 3 and work["sampling"]["strength"] == 3
    box = profile["box"]
    assert box == {"gpu": "A10", "cpu": 1, "memory": 6144}
    measurement = profile["measurement"]
    data = json.dumps(dict(model=model, box=box, workload=work), sort_keys=True, separators=(",", ":"))
    assert hashlib.sha256(data.encode()).hexdigest() == measurement["profile_sha256"]
    assert measurement["app_usd"] > 0
    assert set(measurement["phases"]) == {"setup", "training", "control", "attached"}
    assert all(row["seconds"] > 0 for row in measurement["phases"].values())
