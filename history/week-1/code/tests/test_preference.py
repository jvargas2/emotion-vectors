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


def test_activity_token_mask():
    import torch

    from emotion_vectors.preference import activity_spans, token_mask

    text = "Would you prefer to (A) eat cake or (B) go home?"
    sp = activity_spans(text, "eat cake", "go home")
    assert [text[s:e] for s, e in sp] == ["eat cake", "go home"]
    pieces = ["Would", " you prefer to", " (A)", " eat", " cake", " or", " (B)", " go", " home?"]
    offs, pos = [], 0
    for piece in pieces:
        offs.append([pos, pos + len(piece)])
        pos += len(piece)
    offsets = torch.tensor(offs + [[0, 0]])  # last: a special token
    m = token_mask(offsets, [sp[0]])
    assert m.tolist() == [0, 0, 0, 1, 1, 0, 0, 0, 0, 0]


def test_steered_split_balanced():
    from emotion_vectors.paper import ACTIVITIES
    from emotion_vectors.preference import steered_split

    s = steered_split(0)
    assert len(s) == 32
    for c in {c for c, _, _ in ACTIVITIES}:
        assert sum(1 for i in s if ACTIVITIES[i][0] == c) == 4
