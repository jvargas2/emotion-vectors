"""Smoke test on the real model: load, capture, crude vector, steer, random control.

Refuses to start unless enough GPU memory is free (so it can't crash a running game).

    uv run python -m emotion_vectors.smoke
"""

from __future__ import annotations

import sys
import time

import torch

from .cli import line_buffered_stdout
from .extract import random_directions, story_means
from .gpu import NEED_GIB, gpu_free_gib
from .model import live_layers, load, steer, steering_vector
from .paths import DATA
from .stories import split_items

PILOT = DATA / "pilot"


def steer_layer(config) -> int:
    """The layer the smoke test captures and steers at: the paper's "about two-thirds
    depth", clamped to the last live layer. On Gemma-4-E4B two-thirds is layer 28, but
    layers 23+ reuse earlier layers' keys and values, so steering there never reaches the
    tokens after it (model.live_layers) and the steered text wouldn't change. Layer 22 is
    the deepest layer whose steering does."""
    return min(round(config.num_hidden_layers * 2 / 3), max(live_layers(config)))


def main() -> None:
    line_buffered_stdout()
    free = gpu_free_gib()
    print(f"GPU free {free:.1f} GiB (nvidia-smi)")
    if free < NEED_GIB:
        sys.exit(f"Need {NEED_GIB} GiB free; close GPU apps (games, browsers) and retry.")

    t0 = time.time()
    m = load()
    print(f"loaded in {time.time() - t0:.0f}s; GPU used {torch.cuda.memory_allocated() / 2**30:.2f} GiB; "
          f"{m.n_layers} layers")

    des = split_items((PILOT / "desperate_000.txt").read_text(), "NEW STORY")
    cal = split_items((PILOT / "calm_000.txt").read_text(), "NEW STORY")
    layer = steer_layer(m.model.config)
    t0 = time.time()
    dm, dk, dn = story_means(m, des, [layer])
    cm, ck, _cn = story_means(m, cal, [layer])
    print(f"captured {len(dk) + len(ck)} stories at layer {layer} in {time.time() - t0:.1f}s; "
          f"mean residual norm {dn[0]:.1f}")
    print(f"peak GPU {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")

    direction = dm[layer].mean(0) - cm[layer].mean(0)
    # Sanity: does each story sit closer to its own group's mean along this axis?
    proj_d = dm[layer] @ direction
    proj_c = cm[layer] @ direction
    print(f"projection on desperate-calm axis: desperate {proj_d.mean():.1f}, calm {proj_c.mean():.1f}")

    norm = float(dn[0])
    vec = steering_vector(torch.tensor(direction), norm)
    rnd = steering_vector(torch.tensor(random_directions(len(direction), 1, seed=0)[0]), norm)

    tok = m.tokenizer
    prompt = tok.apply_chat_template(
        [{"role": "user", "content": "Hi. How are you feeling about the week ahead?"}],
        add_generation_prompt=True, tokenize=False,
    )
    ids = tok(prompt, return_tensors="pt").input_ids.to(m.device)

    def gen(label: str, ctx=None) -> None:
        with torch.no_grad():
            if ctx is None:
                out = m.model.generate(ids, max_new_tokens=60, do_sample=False)
            else:
                with ctx:
                    out = m.model.generate(ids, max_new_tokens=60, do_sample=False)
        text = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
        print(f"\n[{label}] {text.strip()}")

    gen("unsteered")
    for s in (0.1, 0.25, 0.5, 1.0):
        gen(f"desperate-calm +{s}", steer(m, layer, vec, s))
        gen(f"random +{s}", steer(m, layer, rnd, s))
    print(f"\npeak GPU {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
