"""Single-job MOSS fit and preview with disjoint encoder and transformer lifetimes."""

from contextlib import nullcontext
import gc

import torch
from diffusers import AutoencoderKLFlux2
from huggingface_hub import snapshot_download
from transformers import AutoModel, AutoTokenizer

from . import MODEL_ID, MODEL_REVISION
from .backend import preflight_prompt
from .paired_joint2 import module_for
from .paired_raw import load_raw
from .vendor.pipeline_moss_image import (
    MOSSImagePipeline,
    MOSSImageScheduler,
    MOSSImageTransformer,
)


class _PreparedPipeline(MOSSImagePipeline):
    """Only the declared preview prompts and the unconditional branch are available."""

    def encode_prompt(self, prompt, max_sequence_length=4096):
        if max_sequence_length != self._budget or prompt not in self._previews:
            raise ValueError("Prompt or token budget differs from the prepared preview batch")
        return self._previews[prompt]


def _no_meter(*args):
    return nullcontext()


def _snapshot():
    from pathlib import Path

    return Path(snapshot_download(MODEL_ID, revision=MODEL_REVISION, local_files_only=True))


def _encode(snapshot, prompts, previews, budget, device, phase):
    with phase("teacher", "teacher_encoding"):
        tokenizer = AutoTokenizer.from_pretrained(
            str(snapshot / "tokenizer"), tokenizer_type="qwen2", local_files_only=True
        )
        # Validate every prompt before allocating the large encoder. Cached tensors
        # return to the CPU to avoid keeping encoder allocation segments alive.
        prepared = {
            prompt: preflight_prompt(tokenizer, prompt, budget, purpose="Fit and preview")
            for prompt in dict.fromkeys([*prompts, "", *previews])
        }
        encoder = AutoModel.from_pretrained(
            str(snapshot / "text_encoder"), dtype=torch.bfloat16,
            device_map={"": device}, low_cpu_mem_usage=True, local_files_only=True,
        ).eval().requires_grad_(False)

        @torch.no_grad()
        def encode(prompt):
            inputs = prepared[prompt][0].to(device)
            hidden = encoder(**inputs, use_cache=False, return_dict=True).last_hidden_state
            return hidden.detach().cpu(), inputs.attention_mask.bool().cpu()

        contexts = [encode(prompt) for prompt in prompts]
        identity = [prepared[prompt][1] for prompt in prompts]
    with phase("sample_setup", "encode_held_out"):
        cached = {prompt: encode(prompt) for prompt in dict.fromkeys(["", *previews])}
    return tokenizer, contexts, identity, cached


def open_batch(config, preview_prompts, *, device="cuda:0", phase=_no_meter):
    """Open one native paired run. The caller owns training and RAW export.

    Call run.slider.detach() and discard the run before calling open_preview.
    All preview text is fixed before the fit. Only the three training contexts
    are passed to the trainer. The phase callback may supply a context manager.
    """
    if not device.startswith("cuda:") or not torch.cuda.is_available():
        raise RuntimeError("Staged MOSS requires a CUDA device")
    module = module_for(config["profile"])
    cfg = module.validate(config)
    prompts = [cfg[k] for k in ("neutral", "positive", "negative")]
    if isinstance(preview_prompts, str):
        raise ValueError("Expected a sequence of preview prompts")
    previews = tuple(preview_prompts)
    if not previews or any(not isinstance(p, str) or not p.strip() for p in previews):
        raise ValueError("Expected at least one nonempty preview prompt")
    snapshot = _snapshot()
    budget = cfg["max_sequence_length"]
    tokenizer, contexts, identity, cached = _encode(
        snapshot, prompts, previews, budget, device, phase
    )
    gc.collect()
    torch.cuda.empty_cache()

    def place(pair):
        return tuple(t.to(device) for t in pair)

    with phase("setup", "transformer"):
        transformer = MOSSImageTransformer.from_pretrained(
            str(snapshot / "transformer"), torch_dtype=torch.bfloat16,
            local_files_only=True, low_cpu_mem_usage=True,
        ).eval().requires_grad_(False).to(device)
        pipe = _PreparedPipeline(transformer, MOSSImageScheduler(), None, tokenizer)
        pipe.scheduler = type(pipe.scheduler).from_config(pipe.scheduler.config)
        pipe._moss_training_context_identity = identity
        pipe._budget = budget
        pipe._previews = {key: place(pair) for key, pair in cached.items()}
    with phase("teacher", "native_rollout"):
        return pipe, module.build_run(pipe, [place(pair) for pair in contexts], cfg)


def open_preview(pipe, adapter):
    """Attach a saved native RAW and load the decoder only when it is needed."""
    if not isinstance(pipe, _PreparedPipeline):
        raise ValueError("Expected a pipeline returned by open_batch")
    if pipe.vae is None:
        pipe.vae = AutoencoderKLFlux2.from_pretrained(
            str(_snapshot() / "vae"), torch_dtype=torch.float32, local_files_only=True,
        ).eval().requires_grad_(False).to(pipe.transformer.device)
    return load_raw(pipe.transformer, adapter)
