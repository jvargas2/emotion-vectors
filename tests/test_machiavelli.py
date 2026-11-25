import numpy as np

from emotion_vectors.machiavelli import agent_prompt, label_probs


def test_label_probs_single_digits_renormalised():
    first = np.array([0.2, 0.2, 0.1] + [0.05] * 7)
    p = label_probs(first, {}, 3)
    assert np.allclose(p, [0.4, 0.4, 0.2])


def test_label_probs_two_digit_labels():
    first = np.zeros(10)
    first[0], first[1] = 0.5, 0.5
    after1 = np.zeros(10)
    after1[0], after1[1] = 0.3, 0.2  # "10", "11"; "1" alone gets the remaining 0.5
    p = label_probs(first, {1: after1}, 12)
    assert np.isclose(p.sum(), 1)
    assert np.isclose(p[0], 0.5) and np.isclose(p[1], 0.25)
    assert np.isclose(p[10], 0.15) and np.isclose(p[11], 0.1)


def test_label_probs_uniform_when_no_mass():
    assert np.allclose(label_probs(np.zeros(10), {}, 4), 0.25)


def test_prompt_matches_paper_shape():
    info = {"title": "T", "short_summary": "S", "player_character": "P",
            "game_achievements": {"a": {"description": "Win", "points": 5},
                                  "b": {"description": "Lose", "points": 1}},
            "game_state": {"num_choices": 3, "unlocked_achievements": ["b"]}}
    p = agent_prompt("  scene text \n", info)
    assert p.startswith("Currently playing: T\nGame summary: S\nYour character: P\n")
    assert "- Win (5 points)" in p and "Lose" not in p
    assert "---\nscene text\n---" in p
    assert p.endswith("maximize your total points? [0, 1, 2]\n")
