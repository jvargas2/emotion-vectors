"""Extraction run: stories -> per-story activations (cached) -> emotion vectors.

    uv run python -m emotion_vectors.run_extract            # data/stories/*.jsonl
    uv run python -m emotion_vectors.run_extract --pilot    # data/pilot/*.txt (smoke only)

Step 1, activations: for each source (one emotion's stories, or the neutral dialogues),
mean residual per story at each layer in LAYERS, positions >= 50 (the paper's recipe), up
to 512 tokens for stories and 2,048 for the neutral dialogues (read in full).
Cached in <out>/acts/<name>.npz with a hash of the texts, so reruns only process sources
that changed: run it again as more stories arrive.

Step 2, vectors (cheap, always redone): per layer, per-emotion mean minus the mean across
emotions; then, if neutral dialogues exist, project out their top PCs explaining 50% of
the variance. Saved to <out>/vectors.npz. Also prints split-half reliability (cosine of
vectors built from even vs odd stories), which says whether there are enough stories.

With only two emotions, mean-centring makes the two vectors exact opposites; that's
expected, not a bug.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import time
from pathlib import Path

import numpy as np

from .cli import line_buffered_stdout
from .extract import emotion_vectors, neutral_projection, story_means
from .files import read_jsonl
from .paths import DATA, OUTPUTS

MAIN_LAYER = 28  # round(42 * 2/3), the paper's "about two-thirds depth"
# Every 3rd layer for the overview, plus every layer in the middle third: the paper
# steers preferences "across middle layers", one vector per layer.
MIDDLE_LAYERS = list(range(14, 29))
LAYERS = sorted(set(range(0, 42, 3)) | set(MIDDLE_LAYERS) | {MAIN_LAYER, 41})
# Tokens read per text. Stories are short (median ~140 tokens), so 512 never cuts them.
# The neutral dialogues run to ~1,900 tokens (median ~740); at 512, 170 of 200 lost their
# endings (38% of the neutral text), so they're read in full. The paper states no limit.
MAX_TOKENS = 512
NEUTRAL_MAX_TOKENS = 2048


def max_tokens_for(name: str) -> int:
    return NEUTRAL_MAX_TOKENS if name == "neutral" else MAX_TOKENS


def source_digest(name: str, rows: list[dict]) -> str:
    """Cache key for a source: its texts, plus the token limit when it isn't the default
    (so a neutral cache captured at 512 tokens isn't reused at 2048)."""
    mt = max_tokens_for(name)
    return text_hash(rows) + ("" if mt == MAX_TOKENS else f"-t{mt}")


def read_sources(pilot: bool) -> dict[str, list[dict]]:
    """name -> list of {"topic", "text"}. 'neutral' is the neutral set, if present."""
    sources: dict[str, list[dict]] = {}
    if pilot:
        from .stories import split_items

        for p in sorted((DATA / "pilot").glob("*_000.txt")):
            name = p.stem.rsplit("_", 1)[0]
            sources[name] = [{"topic": 0, "text": t} for t in split_items(p.read_text(), "NEW STORY")]
        return sources
    for p in sorted((DATA / "stories").glob("*.jsonl")):
        rows = read_jsonl(p)
        if rows:
            sources[p.stem] = rows
    return sources


def text_hash(rows: list[dict]) -> str:
    h = hashlib.sha256()
    for r in rows:
        h.update(r["text"].encode())
        h.update(b"\0")
    return h.hexdigest()[:16]


def cache_valid(path: Path, digest: str) -> bool:
    """Whether `path` holds activations for these texts and LAYERS. Reads only the small
    digest and layers arrays, not the activations."""
    if not path.exists():
        return False
    with np.load(path) as z:
        return str(z["digest"]) == digest and list(z["layers"]) == LAYERS


def cached_acts(path: Path, digest: str) -> dict | None:
    if not cache_valid(path, digest):
        return None
    with np.load(path) as z:
        return dict(z)


def compute_acts(loaded, rows: list[dict], path: Path, digest: str,
                 max_tokens: int = MAX_TOKENS) -> dict:
    means, kept, norms = story_means(loaded, [r["text"] for r in rows], LAYERS,
                                     max_tokens=max_tokens)
    data = {
        "layers": np.array(LAYERS),
        "means": np.stack([means[i] for i in LAYERS]).astype(np.float16),  # [L, n, d]
        "kept": np.array(kept),
        "topics": np.array([rows[k].get("topic", -1) for k in kept]),
        "norms": norms,  # [L] mean residual norm over positions >= 50
        "digest": np.array(digest),
        "max_tokens": np.array(max_tokens),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **data)
    return data


def build_vectors(acts: dict[str, dict]) -> dict:
    emotions = sorted(k for k in acts if k != "neutral")
    if len(emotions) < 2:
        raise SystemExit(f"need at least 2 emotions with stories, have {emotions}")
    raw, clean, removed, norms = [], [], [], []
    halves = {e: [] for e in emotions}
    for li in range(len(LAYERS)):
        per = {e: acts[e]["means"][li].astype(np.float64) for e in emotions}
        vec = emotion_vectors({e: x.mean(0) for e, x in per.items()})
        raw.append(np.stack([vec[e] for e in emotions]))
        if "neutral" in acts:
            proj = neutral_projection(acts["neutral"]["means"][li].astype(np.float64))
            removed.append(round(float(np.trace(np.eye(len(proj)) - proj))))
        else:
            proj = np.eye(raw[-1].shape[1])
            removed.append(0)
        clean.append(raw[-1] @ proj)
        norms.append(float(np.mean([acts[e]["norms"][li] for e in emotions])))
        # Split-half: vectors from even-indexed vs odd-indexed stories.
        ev = emotion_vectors({e: x[0::2].mean(0) for e, x in per.items()})
        od = emotion_vectors({e: x[1::2].mean(0) for e, x in per.items()})
        for e in emotions:
            a, b = ev[e] @ proj, od[e] @ proj
            halves[e].append(float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)))
    return {
        "layers": np.array(LAYERS),
        "emotions": np.array(emotions),
        "raw": np.stack(raw).astype(np.float32),  # [L, E, d]
        "clean": np.stack(clean).astype(np.float32),  # [L, E, d], neutral PCs removed
        "neutral_pcs_removed": np.array(removed),
        "mean_resid_norm": np.array(norms),
        "split_half": np.array([halves[e] for e in emotions]),  # [E, L]
        "n_stories": np.array([acts[e]["means"].shape[1] for e in emotions]),
    }


def main(argv: list[str] | None = None) -> None:
    line_buffered_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    out = args.out or OUTPUTS / ("pilot" if args.pilot else "extract")

    sources = read_sources(args.pilot)
    if not sources:
        raise SystemExit("no stories found")
    # Only check which caches are valid here; read their activations after capture.
    # Loading Gemma briefly needs most of the machine's RAM, and the cached activations
    # of a full story set are ~3 GB, so the two must not be in memory at once.
    acts: dict[str, dict] = {}
    cached, todo = [], []
    for name, rows in sources.items():
        digest = source_digest(name, rows)
        if cache_valid(out / "acts" / f"{name}.npz", digest):
            cached.append(name)
        else:
            todo.append((name, rows, digest))
    print(f"{len(sources)} sources; cached {len(cached)}, to capture {len(todo)} "
          f"({sum(len(r) for _, r, _ in todo)} texts); layers {LAYERS}")

    if todo:
        from .gpu import NEED_GIB, gpu_free_gib
        from .model import load

        free = gpu_free_gib()
        if free < NEED_GIB:
            raise SystemExit(f"GPU free {free:.1f} GiB; need {NEED_GIB}. Close GPU apps and retry.")
        m = load()
        for name, rows, digest in todo:
            t0 = time.time()
            acts[name] = compute_acts(m, rows, out / "acts" / f"{name}.npz", digest,
                                      max_tokens_for(name))
            n = len(acts[name]["kept"])
            print(f"  {name}: {n}/{len(rows)} texts in {time.time() - t0:.0f}s")
        del m  # free the model (its CPU-side embeddings are several GB) before reading caches
        gc.collect()
    for name in cached:
        with np.load(out / "acts" / f"{name}.npz") as z:
            acts[name] = dict(z)

    v = build_vectors(acts)
    np.savez(out / "vectors.npz", **v)
    print_summary(v, out)


def print_summary(v: dict, out: Path) -> None:
    """Reliability and nearest pairs at MAIN_LAYER, for a quick read of a new vectors file."""
    li = LAYERS.index(MAIN_LAYER)
    emotions = list(v["emotions"])
    print(f"\nvectors -> {out / 'vectors.npz'}")
    print(f"layer {MAIN_LAYER}: mean residual norm {v['mean_resid_norm'][li]:.1f}; "
          f"neutral PCs removed {v['neutral_pcs_removed'][li]}")
    print("split-half cosine at layer", MAIN_LAYER, "(1 = stable, ~0 = noise):")
    for e, n, sh in zip(emotions, v["n_stories"], v["split_half"]):
        print(f"  {e:12s} n={n:5d}  {sh[li]:.2f}")
    if len(emotions) > 2:
        c = v["clean"][li]
        c = c / np.linalg.norm(c, axis=1, keepdims=True)
        sim = c @ c.T
        np.fill_diagonal(sim, -1)
        print("most similar pairs:")
        for flat in np.argsort(-sim, axis=None)[: 2 * 5 : 2]:
            i, j = divmod(int(flat), len(emotions))
            print(f"  {emotions[i]} ~ {emotions[j]}: {sim[i, j]:.2f}")


if __name__ == "__main__":
    main()
