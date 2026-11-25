import numpy as np

from emotion_vectors.control import fake_vectors, matched_strength, shuffled_groups, typical_group


def test_shuffled_groups_partition_with_sizes():
    groups = shuffled_groups([3, 5, 2], seed=4)
    assert [len(g) for g in groups] == [3, 5, 2]
    assert sorted(np.concatenate(groups).tolist()) == list(range(10))
    again = shuffled_groups([3, 5, 2], seed=4)
    assert all((a == b).all() for a, b in zip(groups, again))


def test_fakes_lose_the_signal_real_groups_carry():
    # Two "emotions" that differ strongly along axis 0; shuffling must wash that out.
    rng = np.random.default_rng(0)
    d, n = 8, 400
    a = rng.standard_normal((n, d)) * 0.1
    b = rng.standard_normal((n, d)) * 0.1
    a[:, 0] += 1
    b[:, 0] -= 1
    pooled = np.concatenate([a, b])
    fakes = fake_vectors(pooled, [n, n], seeds=list(range(5)), pick=0)
    assert fakes.shape == (5, d)
    assert np.abs(fakes[:, 0]).max() < 0.2  # real vector would be 1.0 on axis 0
    # different seeds give different fakes
    assert not np.allclose(fakes[0], fakes[1])


def test_fakes_use_the_projection():
    rng = np.random.default_rng(1)
    pooled = rng.standard_normal((60, 4))
    proj = np.diag([1.0, 1.0, 0.0, 1.0])
    f = fake_vectors(pooled, [20, 20, 20], seeds=[0, 1], pick=1, proj=proj)
    assert np.allclose(f[:, 2], 0)


def test_typical_group_picks_most_common_size():
    assert typical_group([500, 50, 50, 500, 50]) == 1
    assert typical_group([1200] * 3) == 0


def test_matched_strength_interpolates_in_log_space():
    strengths = [0.01, 0.02, 0.04]
    kls = [0.001, 0.004, 0.016]  # KL ~ strength^2
    s = matched_strength(strengths, kls, 0.002)
    assert abs(s - 0.01 * np.sqrt(2)) < 1e-9
    assert matched_strength(strengths, kls, 0.004) == 0.02
    assert matched_strength(strengths, kls, 0.1) is None
    assert matched_strength(strengths, kls, 0.0001) is None
