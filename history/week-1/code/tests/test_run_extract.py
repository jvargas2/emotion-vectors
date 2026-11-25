import numpy as np

from emotion_vectors.run_extract import LAYERS, build_vectors


def _acts(means):
    return {"means": means.astype(np.float16), "norms": np.ones(len(LAYERS))}


def test_build_vectors_removes_neutral_direction():
    rng = np.random.default_rng(0)
    L, d, n = len(LAYERS), 16, 40
    shared = np.zeros(d); shared[0] = 5.0  # neutral text varies mostly along dim 0
    signal = np.zeros(d); signal[1] = 1.0  # emotions differ along dim 1
    def stories(sign):
        x = rng.normal(0, 0.1, (L, n, d)) + sign * signal
        x += rng.normal(0, 1, (L, n, 1)) * shared  # nuisance variance on dim 0
        return x
    neutral = rng.normal(0, 0.1, (L, n, d)) + rng.normal(0, 1, (L, n, 1)) * shared
    acts = {"a": _acts(stories(+1)), "b": _acts(stories(-1)), "neutral": _acts(neutral)}
    v = build_vectors(acts)
    assert list(v["emotions"]) == ["a", "b"]
    clean = v["clean"][0]
    assert abs(clean[0, 0]) < 1e-2  # dim 0 projected out (signal is ~1)
    assert clean[0, 1] > 0.9 and np.allclose(clean[0], -clean[1], atol=1e-4)
    assert (v["neutral_pcs_removed"] >= 1).all()
    assert (v["split_half"] > 0.9).all()
