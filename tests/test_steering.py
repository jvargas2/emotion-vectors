import numpy as np
import torch

from conftest import write_vectors
from emotion_vectors import steering
from emotion_vectors.extract import random_directions
from emotion_vectors.steering import (emotion_steering, layer_norms, maybe_steer, parse_steer,
                                      random_steering)


def test_layer_norms(tmp_path):
    v = np.load(write_vectors(tmp_path / "v.npz"))
    norms = layer_norms(v)
    assert list(norms) == [0, 14, 16, 18, 20, 22, 28]
    assert norms[16] == float(v["mean_resid_norm"][2])


def test_emotion_steering_is_the_file_vector_at_the_layer_norm(tmp_path):
    v = np.load(write_vectors(tmp_path / "v.npz"))
    vecs = emotion_steering(v, "desperate", [16, 20])
    assert list(vecs) == [16, 20]
    raw = torch.tensor(v["clean"][2, 1])  # layer 16 is index 2; desperate is index 1
    want = raw / raw.norm() * float(v["mean_resid_norm"][2])
    assert torch.allclose(vecs[16], want)
    assert np.isclose(vecs[20].norm().item(), v["mean_resid_norm"][4], rtol=1e-5)


def test_random_steering_one_seeded_direction_per_layer(tmp_path):
    v = np.load(write_vectors(tmp_path / "v.npz"))
    vecs = random_steering(v, 3, [14, 16, 18])
    dirs = random_directions(8, 3, seed=1003)  # random<s> uses seed 1000 + s
    for k, l in enumerate([14, 16, 18]):
        unit = vecs[l] / vecs[l].norm()
        assert torch.allclose(unit, torch.tensor(dirs[k], dtype=torch.float32), atol=1e-6)
        assert np.isclose(vecs[l].norm().item(), layer_norms(v)[l], rtol=1e-5)
    assert not torch.allclose(vecs[14] / vecs[14].norm(), vecs[16] / vecs[16].norm())
    again = random_steering(v, 3, [14, 16, 18])
    assert all(torch.equal(vecs[l], again[l]) for l in vecs)


def test_parse_steer_labels_and_vectors(tmp_path):
    path = write_vectors(tmp_path / "v.npz")
    v = np.load(path)
    assert parse_steer(None, path, [14]) == ("none", None, 0.0)
    assert parse_steer("none", path, [14]) == ("none", None, 0.0)

    label, vecs, scale = parse_steer("calm:0.05", path, [14, 16])
    assert (label, scale) == ("calm+0.05", 0.05)
    assert all(torch.equal(vecs[l], emotion_steering(v, "calm", [14, 16])[l]) for l in (14, 16))

    label, vecs, scale = parse_steer("random2:-0.1", path, [16])
    assert (label, scale) == ("random2-0.1", -0.1)
    assert torch.equal(vecs[16], random_steering(v, 2, [16])[16])

    label, vecs, _ = parse_steer("random:0.1", path, [16])  # bare "random" means random0
    assert label == "random0+0.1" and torch.equal(vecs[16], random_steering(v, 0, [16])[16])


def test_parse_steer_is_still_importable_from_impossible():
    from emotion_vectors.impossible import parse_steer as old

    assert old is parse_steer


def test_maybe_steer(monkeypatch):
    import emotion_vectors.model as model

    calls = []
    monkeypatch.setattr(model, "steer_layers", lambda m, vecs, s: calls.append((vecs, s)) or "ctx")
    assert maybe_steer("m", {1: "v"}, 0.5) == "ctx" and calls == [({1: "v"}, 0.5)]
    with maybe_steer("m", None, 0.5) as state:  # no vectors: does nothing
        assert state is None
    assert len(calls) == 1
    assert steering.RANDOM_SEED_OFFSET == 1000


def test_parse_steer_matches_values_from_before_the_refactor(tmp_path):
    """Golden values computed with the pre-refactor impossible.parse_steer (main at
    991a180) on this synthetic file, so a change to seeds, norms or layer order fails."""
    import numpy as np

    from emotion_vectors.steering import parse_steer

    rng = np.random.default_rng(42)
    p = tmp_path / "v.npz"
    np.savez(p, layers=np.array([14, 18, 22]), emotions=np.array(["calm", "desperate"]),
             clean=rng.standard_normal((3, 2, 6)).astype(np.float32),
             mean_resid_norm=np.array([10.0, 20.0, 40.0]))
    golden = {
        "desperate:0.05": ("desperate+0.05", 0.05, {
            22: [31.640442, -6.004326, -7.567811, -12.022579, 9.100405, 16.679298],
            14: [0.857503, -2.12123, -0.112696, -5.721881, 5.898653, 5.21712]}),
        "random2:0.1": ("random2+0.1", 0.1, {
            22: [1.600693, -24.409163, 19.773121, 1.236931, -17.603922, 17.298161],
            14: [3.950822, -5.839371, 4.468389, -2.463523, -3.94135, 2.953484]}),
    }
    for spec, (label, scale, vecs) in golden.items():
        got_label, got, got_scale = parse_steer(spec, p, [22, 14])
        assert (got_label, got_scale) == (label, scale)
        for layer, values in vecs.items():
            assert np.allclose(got[layer].numpy(), values, atol=1e-4), (spec, layer)
