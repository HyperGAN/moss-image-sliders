"""Exercise component lifetimes and prompt isolation without fetching weights."""
from contextlib import nullcontext
from types import SimpleNamespace
import weakref

import pytest
import torch

from moss_sliders.smoke import tiny_model


class Batch(dict):
    def to(self, device):
        return self

    __getattr__ = dict.__getitem__


class Tokenizer:
    def apply_chat_template(self, turns, **kw):
        return turns[0]["content"]

    def __call__(self, prompt, **kw):
        assert kw["truncation"] is False
        ids = torch.tensor([[len(prompt), 1, 2]])
        return Batch(input_ids=ids, attention_mask=torch.ones_like(ids))


def test_staged_conditioning_separates_training_prompts_and_exact_previews(monkeypatch, tmp_path):
    from moss_sliders import staged

    refs = []

    class Encoder(torch.nn.Module):
        def forward(self, input_ids, attention_mask, **kwargs):
            assert not torch.is_grad_enabled() and kwargs["use_cache"] is False
            return SimpleNamespace(last_hidden_state=input_ids.float().unsqueeze(-1))

    def load(*args, **kwargs):
        assert kwargs["local_files_only"] and kwargs["device_map"] == {"": "cpu"}
        encoder = Encoder()
        refs.append(weakref.ref(encoder))
        return encoder

    monkeypatch.setattr(staged.AutoModel, "from_pretrained", load)
    monkeypatch.setattr(staged.AutoTokenizer, "from_pretrained", lambda *a, **kw: Tokenizer())
    phases = []

    def phase(kind, name):
        phases.append(name)
        return nullcontext()

    tok, train, identity, cache = staged._encode(
        tmp_path, ["a", "bb", "ccc"], ["later", "later"], 4, "cpu", phase
    )
    assert phases == ["teacher_encoding", "encode_held_out"]
    assert [v[0][0, 0, 0].item() for v in train] == [1, 2, 3]
    assert len(identity) == 3 and set(cache) == {"", "later"}
    assert refs[0]() is None
    pipe = staged._PreparedPipeline(tiny_model(), staged.MOSSImageScheduler(), None, tok)
    pipe._previews = cache
    pipe._budget = 4
    assert pipe.encode_prompt("later", 4)[0][0, 0, 0] == 5
    assert pipe.encode_prompt("", 4)[1].dtype == torch.bool
    for text, budget in [("ccc", 4), ("later", 5)]:
        with pytest.raises(ValueError, match="prepared"):
            pipe.encode_prompt(text, budget)


def test_invalid_text_budget_fails_before_model_load(monkeypatch, tmp_path):
    from moss_sliders import staged

    monkeypatch.setattr(staged.AutoTokenizer, "from_pretrained", lambda *a, **kw: Tokenizer())
    monkeypatch.setattr(staged.AutoModel, "from_pretrained", lambda *a, **kw: pytest.fail())
    with pytest.raises(ValueError, match="budget"):
        staged._encode(tmp_path, ["a"], ["test"], 2, "cpu", staged._no_meter)


def test_preview_needs_a_prepared_batch():
    from moss_sliders import staged

    with pytest.raises(ValueError, match="open_batch"):
        staged.open_preview(object(), "not-used")
