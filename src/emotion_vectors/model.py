"""Load Gemma-4-E4B in bf16 on a 12 GB GPU and read / steer its residual stream.

The checkpoint is 8.0B parameters, but 2.8B of them are per-layer embedding tables
(`embed_tokens_per_layer`): a lookup, no matmul. They stay in CPU memory, as do the
unused vision and audio towers. Everything that does arithmetic on the text path runs
on the GPU in bf16, so placement changes speed, not numbers.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "google/gemma-4-E4B-it"

# Modules kept off the GPU. Prefix match against module names.
CPU_MODULES = (
    "model.language_model.embed_tokens_per_layer",
    "model.vision_tower",
    "model.audio_tower",
    "model.embed_vision",
    "model.embed_audio",
)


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


def _device_map(model_id: str) -> dict[str, str | int]:
    """Every top-level submodule on GPU 0 except CPU_MODULES."""
    from accelerate import init_empty_weights
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(model_id)
    with init_empty_weights():
        empty = AutoModelForCausalLM.from_config(config)

    dmap: dict[str, str | int] = {}

    def assign(prefix: str, module: torch.nn.Module) -> None:
        if prefix in CPU_MODULES:
            dmap[prefix] = "cpu"
        elif not any(c.startswith(prefix + ".") for c in CPU_MODULES):
            dmap[prefix] = 0
        else:  # an ancestor of a CPU module: split it
            for child_name, child in module.named_children():
                assign(f"{prefix}.{child_name}", child)
            for p_name, _ in module.named_parameters(recurse=False):
                dmap[f"{prefix}.{p_name}"] = 0

    for name, child in empty.named_children():
        assign(name, child)
    return dmap


def load(model_id: str = MODEL_ID) -> Loaded:
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map=_device_map(model_id),
    )
    model.eval()
    layers = model.model.language_model.layers
    return Loaded(model=model, tokenizer=tokenizer, layers=layers)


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

    h = loaded.layers[layer_id].register_forward_hook(hook)
    try:
        yield
    finally:
        h.remove()


def steering_vector(direction: torch.Tensor, mean_resid_norm: float) -> torch.Tensor:
    """Unit direction times the layer's average residual norm, so `scale` reads as a
    fraction of a typical residual (the paper's convention, e.g. 0.05 or 0.1)."""
    d = direction.float()
    return d / d.norm() * mean_resid_norm
