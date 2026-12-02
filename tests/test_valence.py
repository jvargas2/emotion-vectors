import numpy as np

from emotion_vectors.valence import analyze, read_norms


def test_recovers_valence_axis():
    rng = np.random.default_rng(0)
    val = rng.uniform(1, 9, 20)
    aro = rng.uniform(1, 9, 20)
    d = 64
    ax_v, ax_a = np.eye(d)[0], np.eye(d)[1]
    vecs = 3 * np.outer(val - val.mean(), ax_v) + 1.5 * np.outer(aro - aro.mean(), ax_a)
    vecs += rng.normal(0, 0.3, vecs.shape)
    res = analyze(vecs, val, aro)
    assert res["pc1_valence_r"] > 0.95 and res["pc2_arousal_r"] > 0.9
    assert res["pc1_valence_perm_p"] < 0.01
    assert res["pc1_beats_random_axes"] > 0.9


def test_norms_cover_all_emotions():
    from emotion_vectors.emotions import EMOTIONS

    assert set(read_norms()) == set(EMOTIONS)


def test_pcs_and_r():
    from emotion_vectors.valence import pcs, r

    x = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 0.1], [0.0, -0.1]])
    scores, var = pcs(x)
    assert scores.shape == (4, 2) and np.isclose(var.sum(), 1)
    assert var[0] > 0.98 and np.isclose(abs(scores[0, 0]), 1)
    assert np.isclose(r(np.arange(5.0), 2 * np.arange(5.0)), 1)


def test_permutation_p_and_random_axes():
    from emotion_vectors.valence import permutation_p, random_axis_rs

    x = np.arange(20.0)
    assert permutation_p(x, x, n=200) == 1 / 201  # nothing beats a perfect match
    rng = np.random.default_rng(1)
    assert permutation_p(x, rng.standard_normal(20), n=200) > 0.05
    rs = random_axis_rs(rng.standard_normal((20, 6)), x, n=50)
    assert rs.shape == (50,) and ((rs >= 0) & (rs <= 1)).all()


def test_analyze_orients_pcs_to_be_positive():
    from emotion_vectors.valence import analyze

    rng = np.random.default_rng(2)
    val, aro = rng.uniform(1, 9, 20), rng.uniform(1, 9, 20)
    vecs = -5 * np.outer(val - val.mean(), np.eye(16)[0]) + np.outer(aro - aro.mean(), np.eye(16)[1])
    res = analyze(vecs, val, aro)
    assert res["pc1_valence_r"] > 0.99 and res["pc2_arousal_r"] > 0.99


def test_main_writes_results(tmp_path, capsys):
    import json

    from emotion_vectors.emotions import EMOTIONS
    from emotion_vectors.valence import main

    norms = read_norms()
    names = EMOTIONS + ["not_rated"]
    layers = [14, 28]
    rng = np.random.default_rng(0)
    val = np.array([norms[e][0] if e in norms else 5 for e in names])
    clean = rng.normal(0, 0.1, (2, len(names), 32))
    clean[:, :, 0] += val - val.mean()
    np.savez(tmp_path / "v.npz", layers=np.array(layers), emotions=np.array(names), clean=clean,
             n_stories=np.arange(len(names)))
    out = tmp_path / "valence.json"
    main(["--vectors", str(tmp_path / "v.npz"), "--out", str(out)])
    res = json.loads(out.read_text())
    assert res["emotions"] == EMOTIONS and res["layer"] == 28  # unrated emotion dropped
    assert res["n_stories"] == list(range(20))
    assert set(res["pc1_valence_r_by_layer"]) == {"14", "28"}
    assert res["pc1_valence_r"] > 0.95
    assert "PC1 vs human valence" in capsys.readouterr().out


def test_main_needs_five_rated_emotions(tmp_path):
    import pytest

    from emotion_vectors.valence import main

    np.savez(tmp_path / "v.npz", layers=np.array([28]), emotions=np.array(["calm", "x", "y"]),
             clean=np.zeros((1, 3, 4)), n_stories=np.ones(3))
    with pytest.raises(SystemExit):
        main(["--vectors", str(tmp_path / "v.npz"), "--out", str(tmp_path / "o.json")])
