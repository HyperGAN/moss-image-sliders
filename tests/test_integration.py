from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from PIL import Image

from moss_sliders import MODEL_REVISION
from moss_sliders import artifacts
from moss_sliders import backend
from moss_sliders import cli
from moss_sliders import inference
from moss_sliders.gan import build_run
from moss_sliders.inference import render
from moss_sliders.lora import Slider
from moss_sliders.smoke import tiny_model
from moss_sliders.ui import build_ui
from moss_sliders.vendor.pipeline_moss_image import MOSSImagePipeline, MOSSImageScheduler


def test_official_pipeline_cfg_and_repeatable_generator():
    torch.set_num_threads(1)
    torch.manual_seed(11)
    model = tiny_model()
    slider = Slider(model, rank=2)
    with torch.no_grad():
        for residual in slider.residuals:
            residual.up.weight.fill_(0.03)
    pipe = MOSSImagePipeline(model, MOSSImageScheduler())
    kwargs = dict(prompt_embeds=torch.randn(1, 3, 16),
                  negative_prompt_embeds=torch.randn(1, 2, 16),
                  height=32, width=32, num_inference_steps=2,
                  guidance_scale=3, uncond_skip_layers=[1], output_type='latent')
    def generate(scale):
        with slider.at(scale):
            return pipe(**kwargs, generator=torch.Generator('cpu').manual_seed(42)).images
    first = generate(1)
    assert torch.equal(first, generate(1))
    zero = generate(0)
    assert not torch.equal(first, zero)
    slider.detach()
    assert torch.equal(zero, pipe(**kwargs, generator=torch.Generator('cpu').manual_seed(42)).images)


def test_loader_pins_all_components_and_avoids_remote_code(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    calls = {}
    for name in ['MOSSImageTransformer', 'AutoTokenizer', 'AutoModel', 'AutoencoderKLFlux2']:
        mock = Mock()
        calls[name] = mock.from_pretrained
        monkeypatch.setattr(backend, name, mock)
    pipe = backend.load_pipeline(local_files_only=True, training=True)
    assert pipe.vae is None
    calls['AutoencoderKLFlux2'].assert_not_called()
    for name in ['MOSSImageTransformer', 'AutoTokenizer', 'AutoModel']:
        kwargs = calls[name].call_args.kwargs
        assert kwargs['revision'] == MODEL_REVISION
        assert kwargs['local_files_only'] is True
        assert not kwargs.get('trust_remote_code')
    assert calls['AutoTokenizer'].call_args.kwargs['tokenizer_type'] == 'qwen2'


def test_cpu_real_model_load_refused_before_download(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    with pytest.raises(RuntimeError, match='CUDA'):
        backend.load_pipeline(local_files_only=False)


@pytest.mark.parametrize("negative", ["", "fog over the scene"])
def test_render_controls_forwarded_and_scale_reset(monkeypatch, negative):
    model = tiny_model()
    slider = Slider(model)
    pipe = MOSSImagePipeline(model, MOSSImageScheduler())
    pipe.tokenizer = Mock()
    pipe.tokenizer.apply_chat_template.side_effect = lambda messages, **kwargs: messages[0]['content']
    pipe.tokenizer.return_value = dict(input_ids=torch.ones(1, 3, dtype=torch.long),
                                      attention_mask=torch.ones(1, 3, dtype=torch.long))
    pipe.encode_prompt = Mock(return_value=(torch.randn(1, 3, 16),
                                           torch.ones(1, 3, dtype=torch.bool)))
    captured = []
    shared_render = inference.MossResponseAdapter.render

    def record(adapter, row, *, scale):
        captured.append((row, scale))
        return shared_render(adapter, row, scale=scale)

    monkeypatch.setattr(inference.MossResponseAdapter, 'render', record)
    decoder = Mock(return_value=lambda latent: ['image'])
    monkeypatch.setattr(inference, 'moss_pipeline_decoder', decoder)
    from moss_sliders.sampling import render as sample
    assert sample(pipe, slider, 'hello', scale=-0.5, seed=7, steps=5,
                  width=32, height=32, negative_prompt=negative) == 'image'
    row, scale = captured[0]
    assert scale == -.5 and row.guidance == 3
    assert len(row.schedule.timesteps) == 5
    assert torch.equal(row.latent, torch.randn(row.latent.shape,
                       generator=torch.Generator('cpu').manual_seed(7)))
    assert pipe.encode_prompt.call_args_list == [(("hello",), {'max_sequence_length': 4096}),
                                                ((negative,), {'max_sequence_length': 4096})]
    decoder.assert_called_once()
    assert decoder.call_args.args[0].transformer is pipe.transformer
    assert decoder.call_args.kwargs == {'output_type': 'pil'}
    assert slider.scale == 0
    with pytest.raises(ValueError):
        render(pipe, slider, 'hello', width=513)


def test_gradio_controls_build_offline():
    pytest.importorskip("gradio", reason="UI extra is dependency-blocked and not part of current base qualification")
    slider = Slider(tiny_model())
    demo = build_ui(Mock(), slider)
    config = demo.get_config_file()
    labels = {component['props'].get('label') for component in config['components']}
    assert {'Concept strength', 'Seed', 'Width', 'Height', 'Sampling steps', 'CFG'} <= labels


@pytest.mark.hndl_archive
def test_bfloat16_base_with_float32_adapter_training():
    torch.set_num_threads(1)
    model = tiny_model().to(dtype=torch.bfloat16)
    frozen = {k: v.clone() for k, v in model.state_dict().items()}
    contexts = [(torch.randn(1, 3, 16).bfloat16(), torch.ones(1, 3, dtype=torch.bool))
                for _ in range(3)]
    config = dict(objective='engine_gan_only', pg_version='0.11.0', rank=2, lr=.001,
                  seed=71, resolution=32, rollout_steps=2, strength=1.,
                  batch_size=2, steps=2, critic_width=8)
    run = build_run(MOSSImagePipeline(model, MOSSImageScheduler()), contexts, config)
    before = {k: v.clone() for k, v in run.slider.state_dict().items()}
    result = run.step()
    assert all(p.dtype == torch.float32 for p in run.slider.parameters())
    assert result['g_loss'] == result['g_adv']
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in run.slider.parameters())
    assert any(not torch.equal(before[k], v) for k, v in run.slider.state_dict().items())
    assert all(torch.equal(frozen[k], v) for k, v in model.state_dict().items())


def test_offloaded_vae_decodes_on_pipeline_execution_device():
    from moss_sliders.response_binding import moss_pipeline_decoder

    def decode(z, *, return_dict):
        assert z.device.type == "cpu" and z.shape == (1, 1, 4, 4)
        return (z,)

    vae = SimpleNamespace(device=torch.device("meta"), dtype=torch.float32,
                          bn=SimpleNamespace(running_mean=torch.zeros(4), running_var=torch.ones(4)),
                          config=SimpleNamespace(batch_norm_eps=0), decode=decode)
    pipe = SimpleNamespace(vae=vae, _execution_device=torch.device("cpu"),
                           image_processor=SimpleNamespace(postprocess=lambda images, output_type: images))
    from moss_sliders.sampling import _SamplingPipeline
    image = moss_pipeline_decoder(_SamplingPipeline(pipe, ""))(torch.ones(1, 4, 2, 2))
    assert torch.equal(image, torch.ones(1, 1, 4, 4))


def test_cli_ramp_uses_prepared_sampler_with_offload(tmp_path, monkeypatch):
    model = tiny_model()
    slider = Slider(model)
    execution_device = torch.device("cpu")
    tokenizer = Mock()
    tokenizer.apply_chat_template.side_effect = lambda messages, **kwargs: messages[0]["content"]
    tokenizer.return_value = dict(input_ids=torch.ones(1, 3, dtype=torch.long),
                                 attention_mask=torch.ones(1, 3, dtype=torch.long))
    context = (torch.randn(1, 3, 16), torch.ones(1, 3, dtype=torch.bool))

    def decode(latent, *, return_dict):
        assert latent.device == execution_device
        assert not return_dict
        return (latent,)

    vae = SimpleNamespace(device=torch.device("meta"), dtype=torch.float32, decode=Mock(side_effect=decode),
                          bn=SimpleNamespace(running_mean=torch.zeros(4), running_var=torch.ones(4)),
                          config=SimpleNamespace(batch_norm_eps=0))
    pipe = SimpleNamespace(transformer=model, scheduler=MOSSImageScheduler(), tokenizer=tokenizer,
                           encode_prompt=Mock(return_value=context), vae=vae,
                           _execution_device=execution_device,
                           image_processor=SimpleNamespace(postprocess=lambda *a, **kw: [Image.new("RGB", (4, 4))]),
                           maybe_free_model_hooks=Mock())
    loader = Mock(return_value=pipe)
    monkeypatch.setattr(backend, "load_pipeline", loader)
    monkeypatch.setattr(artifacts, "load_slider", Mock(return_value=slider))
    output = tmp_path / "ramp"
    cli.main(["infer", "--adapter", str(tmp_path / "fixture.safetensors"), "--prompt", "A cup",
              "--scales", "0", "-0.5", "--seed", "7", "--steps", "2", "--device", "cpu",
              "--width", "32", "--height", "32", "--offload", "--output", str(output)])
    assert loader.call_args.kwargs["offload"]
    assert vae.decode.call_count == pipe.maybe_free_model_hooks.call_count == 2
    assert sorted(path.name for path in output.glob("*.png")) == ["00_scale_+0.png", "01_scale_-0.5.png"]
    assert slider.scale == 0
