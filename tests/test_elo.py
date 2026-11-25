import numpy as np

from emotion_vectors.elo import all_pairs, bradley_terry_elo, win_matrix


def test_all_pairs_are_ordered_and_distinct():
    assert all_pairs(3) == [(0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1)]
    assert len(all_pairs(64)) == 4032


def test_win_matrix_averages_both_orders():
    pairs = [(0, 1), (1, 0)]
    w = win_matrix(pairs, np.array([0.9, 0.3]), 2)
    # 0 over 1: 0.9 when shown first, 1 - 0.3 when shown second -> mean 0.8
    assert np.allclose(w, [[0.0, 0.8], [0.2, 0.0]])


def test_bt_recovers_strengths():
    true = np.array([-1.0, 0.0, 0.5, 2.0])
    pairs = all_pairs(4)
    # Option A shown first gets a +0.3 logit position bias; both orders cancel it.
    pa = np.array([1 / (1 + np.exp(-(true[i] - true[j] + 0.3))) for i, j in pairs])
    elo = bradley_terry_elo(win_matrix(pairs, pa, 4))
    assert list(np.argsort(elo)) == [0, 1, 2, 3]
    assert np.isclose(elo.mean(), 1500)
    fitted = (elo - 1500) * np.log(10) / 400
    assert np.corrcoef(fitted, true)[0, 1] > 0.999


def test_bt_equal_strengths_all_1500():
    w = np.full((3, 3), 0.5)
    assert np.allclose(bradley_terry_elo(w), 1500)
