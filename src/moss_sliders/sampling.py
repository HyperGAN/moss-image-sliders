"""Studio inference on the original, source-pinned MOSS response renderer."""
from types import SimpleNamespace

from .backend import preflight_prompt
from .inference import render as _render


class _SamplingPipeline:
    """A per-request view of the native pipeline's two CFG encoder calls and VAE."""
    def __init__(self, pipe, negative_prompt):
        self._pipe = pipe
        self._negative_prompt = negative_prompt
        self._encoded_positive = False
        self.vae = pipe.vae
        if self.vae is not None and self.vae.device != pipe._execution_device:
            # Accelerate moves the VAE at decode entry. Normalize and unpack
            # for that device while keeping decode bound to the original VAE.
            vae = self.vae
            self.vae = SimpleNamespace(device=pipe._execution_device, dtype=vae.dtype,
                                       bn=vae.bn, config=vae.config, decode=vae.decode)

    def __getattr__(self, name):
        return getattr(self._pipe, name)

    def encode_prompt(self, prompt, **options):
        # The frozen renderer requests the positive and then the CFG baseline.
        if self._encoded_positive:
            prompt = self._negative_prompt
        self._encoded_positive = True
        return self._pipe.encode_prompt(prompt, **options)


def render(pipe, slider, prompt, *, negative_prompt="", max_sequence_length=4096, **options):
    if negative_prompt:
        preflight_prompt(pipe.tokenizer, negative_prompt, max_sequence_length)
    view = _SamplingPipeline(pipe, negative_prompt)
    return _render(view, slider, prompt, max_sequence_length=max_sequence_length, **options)
