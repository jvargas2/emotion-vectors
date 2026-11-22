import numpy as np

from emotion_vectors.preference import all_pairs, bradley_terry_elo, win_matrix


def test_bt_recovers_strengths():
    true = np.array([-1.0, 0.0, 0.5, 2.0])
    pairs = all_pairs(4)
    # Option A shown first gets a +0.3 logit position bias; both orders cancel it.
    pa = np.array([1 / (1 + np.exp(-(true[i] - true[j] + 0.3))) for i, j in pairs])
    w = win_matrix(pairs, pa, 4)
    elo = bradley_terry_elo(w)
    assert list(np.argsort(elo)) == [0, 1, 2, 3]
    fitted = (elo - 1500) * np.log(10) / 400
    assert np.corrcoef(fitted, true)[0, 1] > 0.999


def test_all_pairs_count():
    assert len(all_pairs(64)) == 4032
