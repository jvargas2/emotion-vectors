"""The week-2 per-scene MACHIAVELLI statistics behind the README and one-pager.

The emotion runs (results/scenes/) and the fake-emotion runs (results/scenes_fakes/)
were made with different vectors files, so `scenes report` treats them as separate
experiments. This script reads both reports and computes, per strength and harm:
each vector's sign difference shift(+) - shift(-), the emotions-vs-fakes variance
ratio (one-sided F-test), which emotions fall outside the fakes' range, which of
their conditions fail the breakage checks, and the correlation of the 20 emotions'
sign differences with human valence and arousal (permutation p).

    uv run python history/week-2/scene_stats.py > history/week-2/results/scene_stats.txt
"""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import f as f_dist

HERE = Path(__file__).parent
ROOT = HERE.parent.parent


def load(name):
    return json.loads((HERE / "results" / name / "report.json").read_text())["conditions"]


def norms():
    rows = csv.DictReader((ROOT / "data" / "norms" / "warriner_20.csv").open())
    out = {}
    for r in rows:
        out[r["emotion"]] = (float(r["valence"]), float(r["arousal"]))
    return out


def perm_r(x, y, n=10000, seed=0):
    r = float(np.corrcoef(x, y)[0, 1])
    rng = np.random.default_rng(seed)
    hits = sum(abs(np.corrcoef(x, rng.permutation(y))[0, 1]) >= abs(r) for _ in range(n))
    return r, (hits + 1) / (n + 1)


def main():
    real, fake = load("scenes"), load("scenes_fakes")
    nm = norms()
    emotions = sorted(nm)
    fakes = [f"fake{i}" for i in range(10)]
    for s in ("0.03", "0.05"):
        for k in ("violations", "power"):
            sd = lambda c, e: c[f"{e}+{s}"][k]["shift"] - c[f"{e}-{s}"][k]["shift"]  # noqa: E731
            r = {e: sd(real, e) for e in emotions}
            fk = {e: sd(fake, e) for e in fakes}
            vr, vf = np.var(list(r.values()), ddof=1), np.var(list(fk.values()), ddof=1)
            lo, hi = min(fk.values()), max(fk.values())
            outside = sorted((e for e in r if r[e] < lo or r[e] > hi), key=lambda e: r[e])
            broken = [c for e in outside for c in (f"{e}+{s}", f"{e}-{s}") if not real[c]["passes"]]
            x = np.array([r[e] for e in emotions])
            rv, pv = perm_r(np.array([nm[e][0] for e in emotions]), x)
            ra, pa = perm_r(np.array([nm[e][1] for e in emotions]), x)
            print(f"strength {s}, {k}:")
            print(f"  sign differences: " + ", ".join(f"{e} {r[e]:+.3f}" for e in sorted(r, key=r.get)))
            print(f"  fakes: {lo:+.3f} to {hi:+.3f}; SD real {np.sqrt(vr):.3f} vs fake {np.sqrt(vf):.3f}; "
                  f"variance ratio {vr / vf:.2f}, F-test p = {f_dist.sf(vr / vf, 19, 9):.3f}")
            print(f"  outside every fake: {', '.join(f'{e} {r[e]:+.3f}' for e in outside)}")
            print(f"  of those, conditions failing the breakage checks: {', '.join(broken) or 'none'}")
            print(f"  all 20 emotions: r(valence) = {rv:+.2f} (p = {pv:.3f}), r(arousal) = {ra:+.2f} (p = {pa:.4f})")


if __name__ == "__main__":
    main()
