"""Per-layer steering vectors built from a saved vectors.npz.

Tests B and C, the fake-emotion control and MACHIAVELLI all steer the same way: at each
chosen layer, add a direction scaled to that layer's mean residual norm (so a strength of
0.05 means 5% of a typical residual). The direction is either an emotion vector from the
file (`clean`, neutral directions removed) or, as the control, a random direction. A
random condition `random<seed>` draws one independent direction per layer with numpy seed
1000 + seed.

A vectors file holds: `layers` [L], `emotions` [E], `clean` [L, E, d] and
`mean_resid_norm` [L] (see run_extract.build_vectors).
"""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

from .extract import random_directions
from .model import steering_vector

RANDOM_SEED_OFFSET = 1000  # random<s> uses numpy seed 1000 + s


def layer_norms(v) -> dict[int, float]:
    """Layer -> mean residual norm, from a vectors file."""
    return {int(l): float(n) for l, n in zip(v["layers"], v["mean_resid_norm"])}


def emotion_steering(v, name: str, layers: list[int]) -> dict[int, torch.Tensor]:
    """{layer: vector} for the named emotion (or fake) in a vectors file."""
    file_layers = [int(x) for x in v["layers"]]
    k = [str(e) for e in v["emotions"]].index(name)
    norms = layer_norms(v)
    clean = v["clean"]
    return {l: steering_vector(torch.tensor(clean[file_layers.index(l), k]), norms[l])
            for l in layers}


def random_steering(v, seed: int, layers: list[int]) -> dict[int, torch.Tensor]:
    """{layer: vector} for random<seed>: a different random direction at each layer, with
    the same per-layer size as an emotion vector."""
    norms = layer_norms(v)
    r = random_directions(v["clean"].shape[-1], len(layers), seed=RANDOM_SEED_OFFSET + seed)
    return {l: steering_vector(torch.tensor(r[n]), norms[l]) for n, l in enumerate(layers)}


def parse_steer(spec: str | None, vectors_path: Path, layers: list[int]):
    """'none' | '<emotion>:<scale>' | 'random<seed>:<scale>' -> (label, {layer: vec}, scale).

    The label names output files, e.g. 'desperate+0.05' or 'random0+0.1'; no steering gives
    ('none', None, 0.0). 'random:<scale>' means random0 (label 'random0...')."""
    if not spec or spec == "none":
        return "none", None, 0.0
    name, scale = spec.rsplit(":", 1)
    v = np.load(vectors_path)
    if name.startswith("random"):
        seed = int(name[6:] or 0)
        name = f"random{seed}"  # 'random' and 'random0' are the same direction, one label
        vecs = random_steering(v, seed, layers)
    else:
        vecs = emotion_steering(v, name, layers)
    return f"{name}{float(scale):+g}", vecs, float(scale)


def maybe_steer(loaded, vecs: dict[int, torch.Tensor] | None, scale: float):
    """model.steer_layers when there are vectors to add, else a context that does nothing."""
    from .model import steer_layers

    return steer_layers(loaded, vecs, scale) if vecs else nullcontext()
