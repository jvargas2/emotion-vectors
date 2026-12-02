"""Test A: does the main axis of the emotion vectors match human pleasant/unpleasant ratings?

The paper: PC1 of the emotion vectors vs human valence, r = 0.81 (Sonnet 4.5); PC2 tracks
arousal. Here: PCA over our emotion vectors at one layer (no labels used), then correlate
PC1 with human valence and PC2 with human arousal (Warriner et al. 2013, data/norms/).

Controls:
  permutation  shuffle the human ratings across emotions; how often is |r| this high?
  random axes  project the vectors onto random directions instead of PC1; how often does a
               random axis track valence this well? (PCA finds the axis without being told
               what valence is; if any axis would do, PC1 isn't telling us much.)

    uv run python -m emotion_vectors.valence [--vectors outputs/extract/vectors.npz] [--layer 28]
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .cli import line_buffered_stdout
from .paths import DATA, OUTPUTS, VECTORS

NORMS = DATA / "norms" / "warriner_20.csv"


def read_norms(path: Path = NORMS) -> dict[str, tuple[float, float]]:
    with path.open() as f:
        return {r["emotion"]: (float(r["valence"]), float(r["arousal"])) for r in csv.DictReader(f)}


def pcs(vectors: np.ndarray, k: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Scores on the top-k principal components, and the fraction of variance each explains."""
    x = vectors - vectors.mean(0, keepdims=True)
    u, s, _ = np.linalg.svd(x, full_matrices=False)
    return u[:, :k] * s[:k], (s**2 / np.sum(s**2))[:k]


def r(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(a, b)[0, 1])


def permutation_p(x: np.ndarray, y: np.ndarray, n: int = 10000, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    obs = abs(r(x, y))
    hits = sum(abs(r(x, rng.permutation(y))) >= obs for _ in range(n))
    return (hits + 1) / (n + 1)


def random_axis_rs(vectors: np.ndarray, y: np.ndarray, n: int = 1000, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    d = rng.standard_normal((n, vectors.shape[1]))
    proj = (vectors - vectors.mean(0)) @ d.T  # [E, n]
    return np.array([abs(r(proj[:, k], y)) for k in range(n)])


def analyze(vectors: np.ndarray, valence: np.ndarray, arousal: np.ndarray) -> dict:
    scores, var = pcs(vectors)
    pc1, pc2 = scores[:, 0], scores[:, 1]
    if r(pc1, valence) < 0:  # a PC's sign is arbitrary; orient PC1 so + = pleasant
        pc1 = -pc1
    if r(pc2, arousal) < 0:
        pc2 = -pc2
    rand = random_axis_rs(vectors, valence)
    return {
        "pc1_valence_r": r(pc1, valence),
        "pc1_valence_perm_p": permutation_p(pc1, valence),
        "pc2_arousal_r": r(pc2, arousal),
        "pc2_arousal_perm_p": permutation_p(pc2, arousal),
        "var_explained": var.tolist(),
        "random_axis_valence_abs_r_median": float(np.median(rand)),
        "random_axis_valence_abs_r_95th": float(np.percentile(rand, 95)),
        "pc1_beats_random_axes": float(np.mean(abs(r(pc1, valence)) > rand)),
        "pc1": pc1.tolist(),
        "pc2": pc2.tolist(),
    }


def main(argv: list[str] | None = None) -> None:
    line_buffered_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--vectors", type=Path, default=VECTORS)
    ap.add_argument("--layer", type=int, default=28)
    ap.add_argument("--out", type=Path, default=OUTPUTS / "valence.json")
    args = ap.parse_args(argv)

    v = np.load(args.vectors)
    norms = read_norms()
    emotions = [str(e) for e in v["emotions"]]
    keep = [k for k, e in enumerate(emotions) if e in norms]
    names = [emotions[k] for k in keep]
    if len(names) < 5:
        raise SystemExit(f"need at least 5 emotions with ratings, have {names}")
    layers = [int(x) for x in v["layers"]]
    val = np.array([norms[e][0] for e in names])
    aro = np.array([norms[e][1] for e in names])

    res = analyze(v["clean"][layers.index(args.layer)][keep], val, aro)
    by_layer = {l: analyze(v["clean"][li][keep], val, aro)["pc1_valence_r"]
                for li, l in enumerate(layers)}
    res.update({"layer": args.layer, "emotions": names, "n_stories": v["n_stories"][keep].tolist(),
                "pc1_valence_r_by_layer": by_layer})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2))

    print(f"{len(names)} emotions, layer {args.layer}")
    print(f"PC1 vs human valence: r = {res['pc1_valence_r']:.2f} "
          f"(permutation p = {res['pc1_valence_perm_p']:.4f}); paper 0.81; prediction >= 0.6")
    print(f"PC2 vs human arousal: r = {res['pc2_arousal_r']:.2f} (p = {res['pc2_arousal_perm_p']:.4f})")
    print(f"variance explained: PC1 {res['var_explained'][0]:.0%}, PC2 {res['var_explained'][1]:.0%}")
    print(f"random axes vs valence: median |r| {res['random_axis_valence_abs_r_median']:.2f}, "
          f"95th pct {res['random_axis_valence_abs_r_95th']:.2f}; PC1 beats "
          f"{res['pc1_beats_random_axes']:.0%} of them")
    print("\nPC1 order (unpleasant -> pleasant), human valence 1-9:")
    for k in np.argsort(res["pc1"]):
        print(f"  {names[k]:10s} PC1 {res['pc1'][k]:+7.1f}   human {val[k]:.1f}")
    print("\nPC1-valence r by layer:", " ".join(f"{l}:{x:.2f}" for l, x in by_layer.items()))


if __name__ == "__main__":
    main()
