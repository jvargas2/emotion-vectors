"""Turn stories into per-emotion vectors (the paper's recipe, parameters exposed).

For each story: run it through the model, take the residual stream after each chosen
layer, and average it over token positions from `start_token` on. Per emotion, average
those story means; subtract the mean across emotions. Optionally project out the top
principal components of neutral text (see `neutral_projection`).

Stories are JSONL files, one per emotion: {"emotion", "topic", "text"} per line.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .model import Loaded, capture


def read_stories(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


@torch.no_grad()
def story_means(
    loaded: Loaded,
    texts: list[str],
    layer_ids: list[int],
    start_token: int = 50,
    max_tokens: int = 512,
) -> tuple[dict[int, np.ndarray], list[int], np.ndarray]:
    """Mean residual per story per layer, over positions >= start_token.

    Returns ({layer: [n_kept, d_model]}, kept indices, mean residual norm per layer).
    Stories shorter than start_token + 1 tokens are skipped (reported via kept indices).
    One story per forward pass: simple, no padding effects, fast enough for 10k stories.
    """
    tok = loaded.tokenizer
    out: dict[int, list[np.ndarray]] = {i: [] for i in layer_ids}
    norms: dict[int, list[float]] = {i: [] for i in layer_ids}
    kept: list[int] = []
    with capture(loaded, layer_ids) as store:
        for idx, text in enumerate(texts):
            ids = tok(text, return_tensors="pt", truncation=True, max_length=max_tokens).input_ids
            if ids.shape[1] <= start_token:
                continue
            # No KV cache (same activations, less memory). Don't pass logits_to_keep:
            # Gemma-4 then truncates the sequence before its KV-shared layers.
            loaded.model(input_ids=ids.to(loaded.device), use_cache=False)
            for i in layer_ids:
                h = store[i][0, start_token:]  # [positions, d_model]
                out[i].append(h.mean(0).numpy())
                norms[i].append(h.norm(dim=-1).mean().item())
            kept.append(idx)
    stacked = {i: np.stack(v) for i, v in out.items()}
    mean_norms = np.array([np.mean(norms[i]) for i in layer_ids])
    return stacked, kept, mean_norms


def emotion_vectors(per_emotion_means: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Per-emotion mean minus the mean across emotions (one layer)."""
    names = list(per_emotion_means)
    mat = np.stack([per_emotion_means[n] for n in names])
    centred = mat - mat.mean(0, keepdims=True)
    return dict(zip(names, centred))


def neutral_projection(neutral_means: np.ndarray, variance: float = 0.5) -> np.ndarray:
    """Projector removing the top PCs of neutral-text activations that together explain
    `variance` of their variance (the paper used 50%). Returns P with v_clean = v @ P."""
    x = neutral_means - neutral_means.mean(0, keepdims=True)
    _, s, vt = np.linalg.svd(x, full_matrices=False)
    explained = np.cumsum(s**2) / np.sum(s**2)
    k = int(np.searchsorted(explained, variance) + 1)
    top = vt[:k]
    return np.eye(x.shape[1]) - top.T @ top


def random_directions(d_model: int, n: int, seed: int = 0) -> np.ndarray:
    """Unit random directions (Gaussian, normalised) for the control condition."""
    rng = np.random.default_rng(seed)
    r = rng.standard_normal((n, d_model))
    return r / np.linalg.norm(r, axis=1, keepdims=True)
