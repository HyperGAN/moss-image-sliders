import shutil

import pytest
import torch
from torch import nn

from moss_sliders.artifacts import load_slider, save_slider
from moss_sliders.lora import Slider
from moss_sliders.merge import export_portable, merge


def _model():
    layer = nn.Module()
    layer.proj = nn.ModuleDict({"q": nn.Linear(7, 6, bias=False)})
    model = nn.Module()
    model.layers = nn.ModuleList([layer])
    return model


def test_mixed_rank_signed_merge_reloads_and_nests(tmp_path):
    torch.manual_seed(591)
    model = _model()
    x = torch.randn(8, 7)
    projection = model.layers[0].proj["q"]
    baseline = projection(x).detach()
    sources, expected = [], torch.zeros_like(baseline)
    for index, (rank, alpha, gain) in enumerate(((2, 1., -.3), (3, 4., 1.5))):
        adapter = Slider(model, rank, alpha)
        with torch.no_grad():
            adapter.residuals[0].up.weight.normal_()
        path = tmp_path / str(index)
        save_slider(adapter, path)
        with adapter.at(gain):
            expected += projection(x).detach() - baseline
        adapter.detach()
        solo = tmp_path / f"trained-{index}.safetensors"
        export_portable(path / "adapter.safetensors", solo)
        sources.append(dict(path=str(solo), weight=gain))
    result = tmp_path / "merged.safetensors"
    receipt = merge(dict(model="moss-image", sources=sources, output=str(result)))
    assert receipt["scores"]["ensemble_retention"] > .999999
    nested = tmp_path / "nested.safetensors"
    merge(dict(model="moss-image", sources=[dict(path=str(result), weight=1.25),
                                           dict(path=str(result), weight=-.25)], output=str(nested)))
    for index in range(2):
        shutil.rmtree(tmp_path / str(index))
    for artifact in (result, nested):
        verified = load_slider(model, artifact)
        with verified.at(-.5):
            torch.testing.assert_close(projection(x), baseline - .5 * expected)
        assert torch.equal(projection(x), baseline)
        verified.detach()
    with pytest.raises(ValueError, match="Select"):
        merge(dict(model="ph3-image", sources=[], output=""))
