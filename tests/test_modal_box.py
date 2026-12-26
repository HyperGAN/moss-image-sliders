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
    assert box == {"gpu": "A10", "cpu": 1, "memory": 3072}
    measurement = profile["measurement"]
    data = json.dumps(dict(model=model, box=box, workload=work), sort_keys=True, separators=(",", ":"))
    assert hashlib.sha256(data.encode()).hexdigest() == measurement["profile_sha256"]
    assert measurement["app_usd"] > 0
    assert measurement["backprop_timer"] == "phase"
    assert measurement["worker_hour_usd"] == 1.0613
    first = measurement["first_update_seconds"] + measurement["app_setup_seconds"]
    assert abs(first - measurement["launcher_to_first_seconds"]) < .003
    assert set(measurement["phases"]) == {"setup", "training", "control", "attached"}
    assert all(row["seconds"] > 0 for row in measurement["phases"].values())


def test_l4_comparison_uses_the_same_worker_and_its_own_measured_charge():
    def entry(filename):
        return json.loads(files("moss_sliders").joinpath(filename).read_text())["profiles"]["moss-image"]

    standard = entry("modal-boxes.json")
    low_cost = entry("modal-boxes-cost.json")
    assert low_cost["box"] == {"gpu": "L4", "cpu": 1, "memory": 3072}
    job = low_cost["workload"]
    assert job == standard["workload"]
    measured = low_cost["measurement"]
    payload = dict(model="moss-image", box=low_cost["box"], workload=job)
    data = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    assert hashlib.sha256(data.encode()).hexdigest() == measured["profile_sha256"]
    assert measured["app_usd"] > 0
    assert measured["backprop_timer"] == "phase"
    assert measured["worker_hour_usd"] == .8113
    first = measured["first_update_seconds"] + measured["app_setup_seconds"]
    assert abs(first - measured["launcher_to_first_seconds"]) < .003
    assert measured["first_update_seconds"] > standard["measurement"]["first_update_seconds"]
    assert len(bytes.fromhex(measured["adapter_sha256"])) == 32
    assert set(measured["phases"]) == {"setup", "training", "control", "attached"}
    assert all(x["seconds"] > 0 and x["device_peak_mib"] > 0 for x in measured["phases"].values())
    assert sum(x["seconds"] for x in measured["phases"].values()) <= measured["worker_seconds"] + .01
    for entry in (standard, low_cost):
        proof = entry["measurement"]
        evidence = entry["evidence"]
        assert evidence["positive"] == evidence["attached_samples"] == 3
        assert evidence["neutral_checks"] == 1
        replay = sum(proof["phases"][arm]["seconds"] for arm in ("control", "attached"))
        total = (proof["backprop_seconds"] + replay) * proof["worker_hour_usd"] / 3600
        assert abs(total - evidence["fit_replay_worker_usd"]) < 1e-6
        assert 0 < total <= proof["app_usd"]
