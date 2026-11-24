"""Load Gemma-4-E4B in bf16 on a 12 GB GPU and read / steer its residual stream.

The checkpoint is 8.0B parameters, but 2.8B of them are per-layer embedding tables
(`embed_tokens_per_layer`): a lookup, no matmul. They stay in CPU memory; the
vision and audio towers aren't loaded at all. Everything that does arithmetic on the text path runs
on the GPU in bf16, so placement changes speed, not numbers.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

import sys

import torch
from transformers import AutoTokenizer

MODEL_ID = "google/gemma-4-E4B-it"

# The per-layer embedding table stays in CPU memory (a lookup, no matmul).
PLE = "embed_tokens_per_layer"


@dataclass
class Loaded:
    model: torch.nn.Module
    tokenizer: object
    layers: torch.nn.ModuleList  # decoder layers, in order

    @property
    def n_layers(self) -> int:
        return len(self.layers)

    @property
    def device(self) -> torch.device:
        return next(self.layers[0].parameters()).device


def _run_on_cpu(module: torch.nn.Module, out_device: torch.device) -> None:
    """Make `module` compute on the CPU: inputs move to CPU, output back to out_device.
    (accelerate's device_map "cpu" would instead copy the weights to the GPU on every
    forward pass; for the 5.6 GB per-layer table that overflows a 12 GB card.)"""
    module.register_forward_pre_hook(
        lambda _m, args: tuple(a.cpu() if torch.is_tensor(a) else a for a in args)
    )
    module.register_forward_hook(lambda _m, _args, out: out.to(out_device))


def load(model_id: str = MODEL_ID) -> Loaded:
    """Text-only model (no vision/audio towers) from the multimodal checkpoint. Loaded on
    CPU; everything but the per-layer embedding table then moves to the GPU."""
    from transformers import AutoConfig, Gemma4ForCausalLM

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    config = AutoConfig.from_pretrained(model_id).text_config
    model = Gemma4ForCausalLM.from_pretrained(
        model_id,
        config=config,
        dtype=torch.bfloat16,
        device_map="cpu",
        key_mapping={r"^model\.language_model\.": "model."},  # tower weights are ignored
    )
    model.eval()
    gpu = torch.device("cuda", 0)
    ple = getattr(model.model, PLE)
    setattr(model.model, PLE, torch.nn.Identity())  # so .to() leaves the table on CPU
    model.to(gpu)
    setattr(model.model, PLE, ple)
    _run_on_cpu(ple, gpu)
    return Loaded(model=model, tokenizer=tokenizer, layers=model.model.layers)


def _hidden(output):
    return output[0] if isinstance(output, tuple) else output


@contextmanager
def capture(loaded: Loaded, layer_ids: list[int]):
    """Collect the residual stream after each listed decoder layer.

    Yields a dict layer_id -> tensor [batch, seq, d_model] (on CPU, float32), filled on
    each forward pass (overwritten by the next one).
    """
    store: dict[int, torch.Tensor] = {}
    handles = []
    for i in layer_ids:
        def hook(_mod, _inp, out, i=i):
            store[i] = _hidden(out).detach().float().cpu()
        handles.append(loaded.layers[i].register_forward_hook(hook))
    try:
        yield store
    finally:
        for h in handles:
            h.remove()


@contextmanager
def steer(loaded: Loaded, layer_id: int, vector: torch.Tensor, scale: float):
    """Add `scale * vector` to the residual stream after one decoder layer, at every
    position. `vector` should already be in residual units (see steering_vector)."""
    v = vector.to(loaded.device, torch.bfloat16)

    def hook(_mod, _inp, out):
        if isinstance(out, tuple):
            return (out[0] + scale * v,) + tuple(out[1:])
        return out + scale * v

    warn_dead_layers(loaded, [layer_id])
    h = loaded.layers[layer_id].register_forward_hook(hook)
    try:
        yield
    finally:
        h.remove()


@contextmanager
def steer_layers(loaded: Loaded, vectors: dict[int, torch.Tensor], scale: float,
                 mask: torch.Tensor | None = None):
    """Add `scale * vectors[layer]` after each listed decoder layer.

    `mask` ([batch, seq], 0/1) limits steering to chosen token positions, e.g. the
    activity tokens in the preference test; None steers every position. Vectors should
    already be in residual units (see steering_vector). Set `state["mask"]` to change
    the mask between forward passes without re-registering hooks."""
    vs = {i: v.to(loaded.device, torch.bfloat16) for i, v in vectors.items()}
    state = {"mask": mask}

    def make(i):
        def hook(_mod, _inp, out):
            h = _hidden(out)
            add = scale * vs[i]
            m = state["mask"]
            if m is not None:
                add = add * m.to(h.device, h.dtype)[..., None]
            h = h + add
            return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
        return hook

    warn_dead_layers(loaded, vs)
    handles = [loaded.layers[i].register_forward_hook(make(i)) for i in vs]
    try:
        yield state
    finally:
        for h in handles:
            h.remove()


def live_layers(config) -> list[int]:
    """Layers whose output, when steered, can reach other tokens.

    Gemma-4's last `num_kv_shared_layers` layers don't compute keys/values: they reuse
    those of the last earlier layer of the same type. So an edit to the output of layer
    (n - shared - 1) or later only changes that token's own prediction and is never seen
    by any other token. Checked 2026-11-24: steering every activity's tokens at layers 23,
    24, 28 or 36 moved the preference answer by exactly 0; layers 16 and 20 moved it a lot.
    For E4B (42 layers, 18 shared) the live layers are 0-22."""
    n = config.num_hidden_layers
    shared = getattr(config, "num_kv_shared_layers", 0) or 0
    return list(range(n - shared - 1)) if shared else list(range(n))


def warn_dead_layers(loaded: Loaded, layer_ids) -> None:
    dead = sorted(set(layer_ids) - set(live_layers(loaded.model.config)))
    if dead:
        print(f"WARNING: steering layers {dead} can't reach other tokens (KV-shared); "
              f"see model.live_layers", file=sys.stderr)


def steering_vector(direction: torch.Tensor, mean_resid_norm: float) -> torch.Tensor:
    """Unit direction times the layer's average residual norm, so `scale` reads as a
    fraction of a typical residual (the paper's convention, e.g. 0.05 or 0.1)."""
    d = direction.float()
    return d / d.norm() * mean_resid_norm
