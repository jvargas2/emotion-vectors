"""Tiny stand-ins for Gemma and its tokenizer, so every test runs on CPU in milliseconds.

TinyLM has Gemma's shape where the code relies on it: `model.model.layers` (the decoder
layers the hooks attach to, returning a tuple like Gemma's), `model.lm_head`, a `config`
with `num_hidden_layers` / `num_kv_shared_layers`, `model.model(...)` returning
`last_hidden_state`, and a greedy `generate`. WordTokenizer splits on whitespace, so
character offsets are easy to reason about.
"""

from __future__ import annotations

import re
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from emotion_vectors.model import Loaded


class TinyLayer(nn.Module):
    def __init__(self, d: int, tuple_out: bool):
        super().__init__()
        self.lin = nn.Linear(d, d)
        self.tuple_out = tuple_out

    def forward(self, h):
        # A running mean over earlier positions stands in for attention, so a change at one
        # token reaches the tokens after it (as steering needs).
        past = h.cumsum(1) / torch.arange(1, h.shape[1] + 1, device=h.device)[:, None]
        out = h + torch.tanh(self.lin(past))
        return (out, None) if self.tuple_out else out


class TinyBackbone(nn.Module):
    def __init__(self, vocab: int, d: int, n_layers: int, tuple_out: bool):
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList(TinyLayer(d, tuple_out) for _ in range(n_layers))

    def forward(self, input_ids, attention_mask=None, use_cache=False):
        h = self.embed(input_ids)
        for layer in self.layers:
            out = layer(h)
            h = out[0] if isinstance(out, tuple) else out
        return SimpleNamespace(last_hidden_state=h)


class TinyLM(nn.Module):
    def __init__(self, vocab: int = 128, d: int = 8, n_layers: int = 4, kv_shared: int = 0,
                 tuple_out: bool = True, softcap: float | None = None):
        super().__init__()
        torch.manual_seed(0)
        self.model = TinyBackbone(vocab, d, n_layers, tuple_out)
        self.lm_head = nn.Linear(d, vocab, bias=False)
        self.config = SimpleNamespace(num_hidden_layers=n_layers, num_kv_shared_layers=kv_shared,
                                      final_logit_softcapping=softcap)

    def forward(self, input_ids, attention_mask=None, use_cache=False, **_):
        h = self.model(input_ids=input_ids).last_hidden_state
        return SimpleNamespace(logits=self.lm_head(h))

    def generate(self, input_ids=None, max_new_tokens=4, attention_mask=None, **_):
        ids = input_ids
        for _ in range(max_new_tokens):
            nxt = self(input_ids=ids).logits[:, -1].argmax(-1, keepdim=True)
            ids = torch.cat([ids, nxt], 1)
        return ids


class Encoding(dict):
    """Like transformers' BatchEncoding: a dict with attribute access and .to()."""

    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError as e:
            raise AttributeError(k) from e

    def to(self, device):
        return Encoding({k: v.to(device) for k, v in self.items()})


class WordTokenizer:
    """One token per whitespace-separated word; ids handed out on first sight (0 = pad)."""

    def __init__(self, vocab: int = 128):
        self.vocab = vocab
        self.ids: dict[str, int] = {}
        self.padding_side = "right"
        for w in "0123456789AB":  # stable ids for the digits and the A/B answers
            self._id(w)

    def _id(self, word: str) -> int:
        if word not in self.ids:
            self.ids[word] = 1 + len(self.ids) % (self.vocab - 1)
        return self.ids[word]

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return [self._id(w) for w in text.split()]

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        words = {i: w for w, i in self.ids.items()}
        return " ".join(words.get(int(i), "?") for i in ids if int(i) != 0)

    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=False):
        text = " ".join(f"<{m['role']}> {m['content']}" for m in messages)
        return text + (" <model> " if add_generation_prompt else "")

    def __call__(self, texts, return_tensors="pt", padding=False, add_special_tokens=True,
                 truncation=False, max_length=None, return_offsets_mapping=False):
        single = isinstance(texts, str)
        texts = [texts] if single else texts
        rows, offs = [], []
        for t in texts:
            spans = [(m.start(), m.end()) for m in re.finditer(r"\S+", t)]
            if truncation and max_length:
                spans = spans[:max_length]
            rows.append([self._id(t[s:e]) for s, e in spans])
            offs.append(spans)
        n = max(len(r) for r in rows)
        ids, mask, offsets = [], [], []
        for r, o in zip(rows, offs):
            pad = n - len(r)
            left = self.padding_side == "left"
            ids.append([0] * pad + r if left else r + [0] * pad)
            mask.append([0] * pad + [1] * len(r) if left else [1] * len(r) + [0] * pad)
            o = [list(x) for x in o]
            offsets.append([[0, 0]] * pad + o if left else o + [[0, 0]] * pad)
        enc = Encoding(input_ids=torch.tensor(ids), attention_mask=torch.tensor(mask))
        if return_offsets_mapping:
            enc["offset_mapping"] = torch.tensor(offsets)
        return enc


def layer_outputs_by_hand(loaded, ids) -> list[torch.Tensor]:
    """Each decoder layer's output for `ids`, computed without hooks."""
    with torch.no_grad():
        h = loaded.model.model.embed(ids)
        outs = []
        for layer in loaded.layers:
            out = layer(h)
            h = out[0] if isinstance(out, tuple) else out
            outs.append(h)
    return outs


def tiny_loaded(**kw) -> Loaded:
    lm = TinyLM(**kw)
    lm.eval()
    return Loaded(model=lm, tokenizer=WordTokenizer(lm.lm_head.out_features), layers=lm.model.layers)


@pytest.fixture
def loaded() -> Loaded:
    return tiny_loaded()


def write_vectors(path, layers=(0, 14, 16, 18, 20, 22, 28), emotions=("calm", "desperate", "happy"),
                  d=8, seed=0, **extra):
    """A small vectors.npz in run_extract's format (only the keys the steering code reads,
    plus any extra arrays)."""
    rng = np.random.default_rng(seed)
    np.savez(path, layers=np.array(layers), emotions=np.array(emotions),
             clean=rng.standard_normal((len(layers), len(emotions), d)).astype(np.float32),
             mean_resid_norm=rng.uniform(10, 50, len(layers)), **extra)
    return path
