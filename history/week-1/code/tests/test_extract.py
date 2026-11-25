import numpy as np

from emotion_vectors.extract import emotion_vectors, neutral_projection, random_directions


def test_emotion_vectors_are_centred():
    rng = np.random.default_rng(1)
    means = {f"e{i}": rng.standard_normal(8) for i in range(5)}
    vecs = emotion_vectors(means)
    assert np.allclose(np.stack(list(vecs.values())).sum(0), 0)
    # differences between emotions are preserved
    assert np.allclose(vecs["e0"] - vecs["e1"], means["e0"] - means["e1"])


def test_neutral_projection_removes_dominant_direction():
    rng = np.random.default_rng(2)
    d = 16
    axis = np.zeros(d)
    axis[3] = 1.0
    # neutral data dominated by one axis
    neutral = rng.standard_normal((200, d)) * 0.1 + np.outer(rng.standard_normal(200) * 10, axis)
    p = neutral_projection(neutral, variance=0.5)
    assert abs(axis @ p @ axis) < 1e-3  # that axis is (almost) gone
    other = np.zeros(d)
    other[0] = 1.0
    assert np.allclose(other @ p, other, atol=1e-2)  # others mostly kept


def test_random_directions_unit_and_seeded():
    a = random_directions(32, 4, seed=7)
    b = random_directions(32, 4, seed=7)
    assert np.allclose(a, b)
    assert np.allclose(np.linalg.norm(a, axis=1), 1)
