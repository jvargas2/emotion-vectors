"""Fake-emotion control: vectors from shuffled stories, compared at matched disruption.

    uv run python -m emotion_vectors.control build        # fakes + real -> outputs/control/vectors.npz
    uv run python -m emotion_vectors.control disruption   # KL curves -> outputs/control/disruption.json
    uv run python -m emotion_vectors.control match        # matched strengths -> outputs/control/matched.json

Why: a random direction the same length as an emotion vector breaks Gemma at strength 0.05
(gibberish), while the emotion vectors don't, so "emotion beats random" may only mean
"emotion is gentler than random". This control fixes both halves of that:

1. Fakes (`build`). Pool every emotion's stories, shuffle them into groups the size of the
   real emotions, and run the groups through the real recipe: group mean minus the mean
   across groups, then remove the neutral-text directions. A fake is one group from one
   shuffle (fake<seed>). It comes from the same stories and the same pipeline as a real
   vector, and uses the same shuffle at every layer, so it is one consistent direction
   through the steered layers, like a real emotion. What it lacks is any shared emotion.
   Needs no model passes: the per-story activations are cached by run_extract.
2. Disruption (`disruption`). For every vector and strength, steer every token at the
   steering layers and measure the mean KL divergence between Gemma's unsteered and
   steered next-token predictions over neutral dialogues. Disruption depends on what a
   direction touches, not on its length, so this is what the comparison should hold fixed.
3. Matching (`match`). At each test strength, the target is the median disruption of the
   real emotions; each fake and random direction gets the strength (interpolated on its
   own curve, in log-log) that reaches the target.

The KL texts are the neutral dialogues, which run_extract also uses to choose the
neutral directions it projects out. Nothing is fitted to the KL itself, and real and fake
vectors are projected the same way, so that overlap treats both alike.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .cli import line_buffered_stdout
from .extract import emotion_vectors, neutral_projection
from .files import read_jsonl
from .paths import DATA, OUTPUTS, VECTORS

OUT = OUTPUTS / "control"
NEUTRAL = DATA / "stories" / "neutral.jsonl"
STRENGTHS = [0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.1, 0.13, 0.16]


# --- 1. fakes -------------------------------------------------------------------------

def shuffled_groups(sizes: list[int], seed: int) -> list[np.ndarray]:
    """Indices into the pooled stories (sum(sizes) of them), shuffled with `seed` and cut
    into consecutive groups of the given sizes."""
    perm = np.random.default_rng(seed).permutation(int(sum(sizes)))
    cuts = np.cumsum(sizes)[:-1]
    return np.split(perm, cuts)


def fake_vectors(pooled: np.ndarray, sizes: list[int], seeds: list[int], pick: int,
                 proj: np.ndarray | None = None) -> np.ndarray:
    """One layer. pooled: [N, d] story means of all emotions, concatenated in the order
    `sizes` describes. For each seed: shuffle into groups, center the group means (the
    real recipe), project, and keep group `pick`. Returns [len(seeds), d]."""
    out = []
    for s in seeds:
        groups = shuffled_groups(sizes, s)
        vec = emotion_vectors({str(g): pooled[idx].mean(0) for g, idx in enumerate(groups)})
        v = vec[str(pick)]
        out.append(v @ proj if proj is not None else v)
    return np.stack(out)


def typical_group(sizes: list[int]) -> int:
    """Index of the first group whose size is the most common real size, so a fake is
    as noisy as a typical emotion (sizes differ while stories are still arriving)."""
    vals, counts = np.unique(sizes, return_counts=True)
    return sizes.index(int(vals[np.argmax(counts)]))


def run_build(args) -> None:
    v = np.load(args.vectors)
    emotions = [str(e) for e in v["emotions"]]
    layers = [int(x) for x in v["layers"]]
    acts_dir = args.vectors.parent / "acts"
    acts = {}
    for e in emotions + ["neutral"]:
        z = np.load(acts_dir / f"{e}.npz")  # NpzFile re-reads on every access: read once
        if [int(x) for x in z["layers"]] != layers:
            raise SystemExit(f"{e}: cached layers differ from vectors.npz; rerun run_extract")
        acts[e] = {"means": z["means"]}
    sizes = [acts[e]["means"].shape[1] for e in emotions]
    pick = typical_group(sizes)
    seeds = list(range(args.n_fakes))
    fakes, recheck = [], []
    for li in range(len(layers)):
        pooled = np.concatenate([acts[e]["means"][li].astype(np.float64) for e in emotions])
        proj = neutral_projection(acts["neutral"]["means"][li].astype(np.float64))
        fakes.append(fake_vectors(pooled, sizes, seeds, pick, proj))
        # Sanity: the unshuffled grouping must reproduce the saved real vectors.
        real = emotion_vectors({e: acts[e]["means"][li].astype(np.float64).mean(0) for e in emotions})
        recheck.append(np.abs(np.stack([real[e] for e in emotions]) @ proj - v["clean"][li]).max()
                       / np.abs(v["clean"][li]).max())
    worst = float(max(recheck))
    if worst > 1e-3:
        raise SystemExit(f"rebuilt real vectors differ from vectors.npz (rel {worst:.1e}); rerun run_extract")
    fakes = np.stack(fakes).astype(np.float32)  # [L, F, d]
    names = emotions + [f"fake{s}" for s in seeds]
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "vectors.npz", layers=v["layers"], emotions=np.array(names),
             kind=np.array(["real"] * len(emotions) + ["fake"] * len(seeds)),
             clean=np.concatenate([v["clean"], fakes], axis=1),
             mean_resid_norm=v["mean_resid_norm"], source=np.array(str(args.vectors)),
             fake_group_size=np.array(sizes[pick]))
    print(f"{len(seeds)} fakes from groups of {sizes[pick]} stories (shuffles of {sum(sizes)}); "
          f"real vectors rebuilt to rel {worst:.1e}")
    for l in (14, 18, 22):
        li = layers.index(l)
        rn = np.linalg.norm(v["clean"][li], axis=1)
        fn = np.linalg.norm(fakes[li], axis=1)
        c = fakes[li] / fn[:, None]
        r = v["clean"][li] / rn[:, None]
        print(f"  layer {l}: raw length real {np.median(rn):.2f}, fake {np.median(fn):.2f}; "
              f"max |cos| fake vs any real {np.abs(c @ r.T).max():.2f}")
    print(f"-> {OUT / 'vectors.npz'}")


# --- 2. disruption --------------------------------------------------------------------

def kl_rows(base_logp, steer_logp):
    """Mean over positions of KL(base || steered); inputs [pos, vocab] log-probs (torch)."""
    return (base_logp.exp() * (base_logp - steer_logp)).sum(-1).mean()


def run_disruption(args) -> None:
    import torch

    from .model import load, steer_layers
    from .steering import emotion_steering, random_steering

    v = np.load(OUT / "vectors.npz")
    use = [l for l in (int(x) for x in v["layers"]) if args.layer_lo <= l <= args.layer_hi]
    names = [str(e) for e in v["emotions"]]
    conds = {n: emotion_steering(v, n, use) for n in names}
    kind = dict(zip(names, (str(k) for k in v["kind"])))
    for s in range(args.n_random):  # the existing control: a different direction per layer
        conds[f"random{s}"] = random_steering(v, s, use)
        kind[f"random{s}"] = "random"
    if args.only:
        conds = {n: c for n, c in conds.items() if n in args.only}
    strengths = args.strengths

    texts = [r["text"] for r in read_jsonl(NEUTRAL)][: args.n_texts]
    OUT.mkdir(parents=True, exist_ok=True)
    path = args.out or OUT / f"disruption_L{use[0]}-{use[-1]}.json"
    # Checkpoint after every text, so a stopped run resumes where it left off. The
    # signature ties the checkpoint to these vectors, conditions and settings.
    partial = path.with_name(path.stem + ".partial.npz")
    sig = run_signature(np.concatenate([v["clean"].ravel(), v["mean_resid_norm"].ravel()]),
                        list(conds), strengths, texts, args.max_tokens, use)
    kl, start = load_disruption_partial(partial, sig, list(conds))
    if kl is None and partial.exists():
        print(f"ignoring {partial}: made with other vectors or settings")
    if kl is None:
        kl, start = {n: np.zeros((len(strengths), len(texts))) for n in conds}, 0
    else:
        print(f"resuming: {start}/{len(texts)} texts already measured in {partial}")
    m = load()
    tok = m.tokenizer
    t0 = time.time()
    with torch.no_grad():
        for ti, text in enumerate(texts):
            if ti < start:
                continue
            ids = tok(text, return_tensors="pt", truncation=True, max_length=args.max_tokens).input_ids.to(m.device)
            base = torch.log_softmax(m.model(input_ids=ids, use_cache=False).logits[0].float(), -1)
            for n, vecs in conds.items():
                for si, s in enumerate(strengths):
                    with steer_layers(m, vecs, s):
                        out = m.model(input_ids=ids, use_cache=False).logits[0].float()
                    kl[n][si, ti] = kl_rows(base, torch.log_softmax(out, -1)).item()
                    del out
            del base
            done = ti + 1
            save_disruption_partial(partial, sig, kl, done)
            print(f"  {done}/{len(texts)} texts ({time.time() - t0:.0f}s)", flush=True)
    path.write_text(json.dumps({
        "layers": use, "strengths": strengths, "n_texts": len(texts), "max_tokens": args.max_tokens,
        "conditions": {n: {"kind": kind[n], "kl_mean": kl[n].mean(1).tolist(),
                           "kl_per_text": kl[n].round(6).tolist()} for n in conds}}, indent=1))
    partial.unlink(missing_ok=True)
    print(f"-> {path}")


def run_signature(clean, names, strengths, texts, max_tokens, layers) -> str:
    """A short hash of everything a disruption measurement depends on."""
    import hashlib

    h = hashlib.sha256(np.ascontiguousarray(clean).tobytes())
    h.update(json.dumps([names, list(strengths), texts, max_tokens, list(layers)]).encode())
    return h.hexdigest()[:16]


def save_disruption_partial(path: Path, sig: str, kl: dict, done: int) -> None:
    tmp = path.with_name(path.name + ".tmp.npz")  # np.savez keeps a .npz suffix as given
    np.savez(tmp, sig=np.array(sig), done=np.array(done), names=np.array(list(kl)),
             kl=np.stack([kl[n] for n in kl]))
    tmp.replace(path)


def load_disruption_partial(path: Path, sig: str, names: list[str]):
    """(kl dict, texts done) from a checkpoint of this same run, else (None, 0)."""
    if not path.exists():
        return None, 0
    try:
        with np.load(path) as z:
            if str(z["sig"]) != sig or z["names"].tolist() != names:
                return None, 0
            return {n: z["kl"][i].copy() for i, n in enumerate(names)}, int(z["done"])
    except Exception:  # noqa: BLE001 -- a damaged checkpoint (the write itself is atomic): start over
        return None, 0


# --- 3. matching ----------------------------------------------------------------------

def matched_strength(strengths, kls, target: float) -> float | None:
    """Strength at which a condition's KL curve reaches `target`, by linear interpolation
    in log(strength) vs log(KL). None if the target is outside the measured range (no
    extrapolation: widen the strength grid instead)."""
    s = np.log(np.asarray(strengths, float))
    k = np.log(np.maximum(np.asarray(kls, float), 1e-12))
    t = np.log(target)
    for i in range(len(s) - 1):
        lo, hi = k[i], k[i + 1]
        if min(lo, hi) <= t <= max(lo, hi):
            f = 0.0 if hi == lo else (t - lo) / (hi - lo)
            return float(np.exp(s[i] + f * (s[i + 1] - s[i])))
    return None


def newest_disruption() -> Path:
    """The most recently written disruption_L*.json (an alphabetical pick would prefer
    L9-9 over L14-22)."""
    found = list(OUT.glob("disruption_L*.json"))
    if not found:
        raise SystemExit(f"no disruption_L*.json in {OUT}; run `python -m emotion_vectors.control "
                         f"disruption` first, or pass --disruption")
    return max(found, key=lambda p: p.stat().st_mtime)


def run_match(args) -> None:
    path = args.disruption or newest_disruption()
    dz = json.loads(Path(path).read_text())
    strengths, conds = dz["strengths"], dz["conditions"]
    real = [n for n, c in conds.items() if c["kind"] == "real"]
    result = {"disruption": str(path), "targets": {}}
    for ts in args.test_strengths:
        if ts not in strengths:
            raise SystemExit(f"test strength {ts} not in the measured grid {strengths}")
        si = strengths.index(ts)
        target = float(np.median([conds[n]["kl_mean"][si] for n in real]))
        matched = {n: (ts if c["kind"] == "real" and not args.all
                       else matched_strength(strengths, c["kl_mean"], target))
                   for n, c in conds.items()}
        result["targets"][str(ts)] = {"kl": target, "strength": matched}
        print(f"\ntest strength {ts}: median real KL {target:.4f}")
        real_kl = sorted(conds[n]["kl_mean"][si] for n in real)
        print(f"  real KL range {real_kl[0]:.4f} - {real_kl[-1]:.4f}")
        for kind in ("real", "fake", "random") if args.all else ("fake", "random"):
            ms = [(n, matched[n]) for n, c in conds.items() if c["kind"] == kind]
            if not ms:
                continue
            txt = ", ".join(f"{n} {s:.4f}" if s is not None else f"{n} out of range" for n, s in ms)
            print(f"  {kind}: {txt}")
    out = args.out or OUT / ("matched_all.json" if args.all else "matched.json")
    out.write_text(json.dumps(result, indent=2))
    print(f"-> {out}")


def main(argv: list[str] | None = None) -> None:
    line_buffered_stdout()
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--vectors", type=Path, default=VECTORS)
    b.add_argument("--n-fakes", type=int, default=10)
    dz = sub.add_parser("disruption")
    dz.add_argument("--n-texts", type=int, default=50)
    dz.add_argument("--max-tokens", type=int, default=256)
    dz.add_argument("--n-random", type=int, default=10)
    dz.add_argument("--strengths", type=float, nargs="+", default=STRENGTHS)
    dz.add_argument("--layer-lo", type=int, default=14)
    dz.add_argument("--layer-hi", type=int, default=22)  # 23+ are dead (model.live_layers)
    dz.add_argument("--only", nargs="*", help="limit to these conditions (timing runs)")
    dz.add_argument("--out", type=Path, default=None)
    mt = sub.add_parser("match")
    mt.add_argument("--disruption", type=Path, default=None)
    mt.add_argument("--test-strengths", type=float, nargs="+", default=[0.05, 0.1])
    mt.add_argument("--all", action="store_true",
                    help="match the real emotions too, each to the median real KL, so every "
                         "vector disturbs Gemma equally (default: real ones stay at the test strength)")
    mt.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    {"build": run_build, "disruption": run_disruption, "match": run_match}[args.cmd](args)


if __name__ == "__main__":
    main()
