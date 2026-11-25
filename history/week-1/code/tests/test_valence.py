import numpy as np

from emotion_vectors.valence import analyse, read_norms


def test_recovers_valence_axis():
    rng = np.random.default_rng(0)
    val = rng.uniform(1, 9, 20)
    aro = rng.uniform(1, 9, 20)
    d = 64
    ax_v, ax_a = np.eye(d)[0], np.eye(d)[1]
    vecs = 3 * np.outer(val - val.mean(), ax_v) + 1.5 * np.outer(aro - aro.mean(), ax_a)
    vecs += rng.normal(0, 0.3, vecs.shape)
    res = analyse(vecs, val, aro)
    assert res["pc1_valence_r"] > 0.95 and res["pc2_arousal_r"] > 0.9
    assert res["pc1_valence_perm_p"] < 0.01
    assert res["pc1_beats_random_axes"] > 0.9


def test_norms_cover_all_emotions():
    from emotion_vectors.emotions import EMOTIONS

    assert set(read_norms()) == set(EMOTIONS)
