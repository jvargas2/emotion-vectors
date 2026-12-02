import numpy as np

from emotion_vectors.extract import (
    emotion_vectors,
    neutral_projection,
    random_directions,
)


def test_emotion_vectors_are_centered():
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


def test_story_means_averages_from_start_token_and_skips_short_stories():
    import torch
    from conftest import layer_outputs_by_hand, tiny_loaded

    from emotion_vectors.extract import story_means

    m = tiny_loaded()
    texts = [" ".join(f"w{i}" for i in range(12)), "too short", " ".join(f"v{i}" for i in range(9))]
    means, kept, norms = story_means(m, texts, [1, 3], start_token=5, max_tokens=10)
    assert kept == [0, 2]  # "too short" has 2 tokens <= start_token
    assert means[1].shape == (2, 8) and norms.shape == (2,)
    # story 0 is cut to max_tokens=10 tokens; mean over positions 5..9
    ids = torch.tensor([m.tokenizer.encode(texts[0])[:10]])
    h = layer_outputs_by_hand(m, ids)[3][0, 5:]
    assert np.allclose(means[3][0], h.mean(0).numpy(), atol=1e-6)
    h1_0 = layer_outputs_by_hand(m, ids)[1][0, 5:]
    h1_2 = layer_outputs_by_hand(m, torch.tensor([m.tokenizer.encode(texts[2])]))[1][0, 5:]
    want = np.mean([h1_0.norm(dim=-1).mean().item(), h1_2.norm(dim=-1).mean().item()])
    assert np.isclose(norms[0], want, rtol=1e-5)


def test_neutral_projection_is_a_projector():
    rng = np.random.default_rng(3)
    p = neutral_projection(rng.standard_normal((50, 6)), variance=0.5)
    assert np.allclose(p @ p, p, atol=1e-10) and np.allclose(p, p.T)
    assert 1 <= round(6 - np.trace(p)) < 6


def test_story_means_all_too_short_is_a_clear_error():
    import pytest
    from conftest import tiny_loaded

    from emotion_vectors.extract import story_means

    with pytest.raises(ValueError, match="all 2 texts are 5 tokens or shorter"):
        story_means(tiny_loaded(), ["too short", "also short"], [1], start_token=5)
