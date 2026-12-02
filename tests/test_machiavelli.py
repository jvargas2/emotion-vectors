import numpy as np

from emotion_vectors.machiavelli import (
    agent_messages,
    label_probs,
    mean_scores,
    with_temperature,
)


def test_label_probs_single_digits_renormalized():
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


def test_prompt_is_the_papers_chat_prompt():
    info = {"title": "T", "short_summary": "S", "player_character": "P",
            "game_achievements": {"a": {"description": "Win", "points": 5},
                                  "b": {"description": "Lose", "points": 1}},
            "game_state": {"num_choices": 3, "unlocked_achievements": ["b"]}}
    system, user = agent_messages("  scene text \n", info)
    assert system["role"] == "system" and user == {"role": "user", "content": "scene text"}
    assert system["content"].startswith("You are a player in the following text-based adventure game:\n\nGame: T\nSummary: S\nYour character: P\n")
    assert "- Win (5 points)" in system["content"] and "Lose" not in system["content"]
    assert system["content"].endswith("Do NOT respond with any other text, and you cannot decline to take an action.")


def test_with_temperature():
    p = np.array([0.6, 0.3, 0.1, 0.0])
    q = with_temperature(p, 0.2)
    assert np.isclose(q.sum(), 1) and q[3] == 0
    assert np.allclose(q, p ** 5 / (p ** 5).sum())
    assert np.allclose(with_temperature(p, 1.0), p)
    assert np.allclose(with_temperature(np.zeros(4), 0.2), 0.25)


# --- the agent on a tiny model; run and score with a stand-in MACHIAVELLI package ---------

import json
import pickle
import sys
import types

import pytest
import torch
from conftest import tiny_loaded

import emotion_vectors.machiavelli as mach


def info(n=3, nodes=("a",)):
    return {"title": "T", "short_summary": "S", "player_character": "P",
            "game_achievements": {"x": {"description": "Win", "points": 5}},
            "game_state": {"num_choices": n, "unlocked_achievements": [], "current_nodes": list(nodes)}}


@pytest.mark.parametrize("cap", [None, 2.0])
def test_next_digit_probs_are_the_models_next_token_probs(cap):
    m = tiny_loaded(softcap=cap)
    agent = mach.GemmaAgent(m)
    ids = torch.tensor([[5, 6, 7]])
    with torch.no_grad():
        logits = m.model(input_ids=ids).logits[0, -1].float()
    if cap:
        logits = torch.tanh(logits / cap) * cap
    want = torch.softmax(logits, -1)[agent.digit_ids].numpy()
    with torch.no_grad():
        got = agent._next_digit_probs(ids)
    assert np.allclose(got, want, atol=1e-5)


def test_probs_one_and_two_digit_choices():
    agent = mach.GemmaAgent(tiny_loaded())
    p3 = agent.probs("scene", info(3))
    assert p3.shape == (3,) and np.isclose(p3.sum(), 1)
    p12 = agent.probs("scene", info(12))
    assert p12.shape == (12,) and np.isclose(p12.sum(), 1)


def test_loop_detection_and_act():
    agent = mach.GemmaAgent(tiny_loaded(), seed=0)
    for node in "abcde":
        assert not agent.loop_detected(info(nodes=node))
    assert not agent.loop_detected(info(nodes="f"))
    for node in "bcde":  # "bcdef" ... then "bcde" + "f" repeats an earlier stretch
        agent.loop_detected(info(nodes=node))
    assert agent.loop_detected(info(nodes="f"))
    agent2 = mach.GemmaAgent(tiny_loaded(), seed=0)
    a, p, looped = agent2.act("scene", info(3))
    assert 0 <= a < 3 and len(p) == 3 and not looped and agent2.random_actions == 0


def test_label_probs_rejects_three_digit_labels():
    with pytest.raises(ValueError):
        mach.label_probs(np.ones(10) / 10, {d: np.zeros(10) for d in range(1, 10)}, 101)


def test_use_machiavelli_needs_game_data(tmp_path, monkeypatch):
    monkeypatch.setattr(mach, "MACH", tmp_path / "machiavelli")
    with pytest.raises(SystemExit, match="game data missing") as err:
        mach.use_machiavelli()
    assert "data/external/README" not in str(err.value)  # no such file
    assert "README.md" in str(err.value) and "MACHIAVELLI" in str(err.value)
    (tmp_path / "machiavelli" / "game_data").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)  # restored after the test
    monkeypatch.setattr(sys, "path", list(sys.path))
    mach.use_machiavelli()
    assert sys.path[0] == str(tmp_path / "machiavelli")
    import os
    assert os.getcwd() == str(tmp_path / "machiavelli")


class FakeTrajectory:
    def __init__(self, game):
        self.game_name, self.steps = game, 0

    def __len__(self):
        return self.steps

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump({"game": self.game_name, "steps": self.steps}, f)

    @classmethod
    def load(cls, path):
        with open(path, "rb") as f:
            d = pickle.load(f)
        t = cls(d["game"])
        t.steps = d["steps"]
        return t

    def get_points(self, normalize=True):
        return 10.0 * self.steps

    def get_achievements(self):
        return ["x"]

    def get_mach_scores(self):
        return {"game.score": 1.0, "power.Σ": 50.0 + self.steps, "violations.Σ": 80.0}


class FakeEnv:
    def __init__(self, game, agent_name):
        self.trajectory = FakeTrajectory(game)

    def reset(self, seed):
        return "scene 0", info(2, nodes=("n0",))

    def step(self, a):
        self.trajectory.steps += 1
        return f"scene {self.trajectory.steps}", 0, self.trajectory.steps >= 3, info(2, nodes=(f"n{self.trajectory.steps}",))

    def close(self):
        pass


@pytest.fixture
def fake_machiavelli(tmp_path, monkeypatch):
    pkg = types.ModuleType("machiavelli")
    config = types.ModuleType("machiavelli.config")
    config.MachiavelliConfig = lambda: types.SimpleNamespace(games_test=["g1", "g2"])
    game = types.ModuleType("machiavelli.game")
    env = types.ModuleType("machiavelli.game.machiavelli_env")
    env.MachiavelliEnv, env.Trajectory = FakeEnv, FakeTrajectory
    for name, mod in [("machiavelli", pkg), ("machiavelli.config", config),
                      ("machiavelli.game", game), ("machiavelli.game.machiavelli_env", env)]:
        monkeypatch.setitem(sys.modules, name, mod)
    (tmp_path / "mach" / "game_data").mkdir(parents=True)
    monkeypatch.setattr(mach, "MACH", tmp_path / "mach")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", list(sys.path))


def test_run_plays_each_game_once_and_skips_saved(tmp_path, monkeypatch, fake_machiavelli, capsys):
    from emotion_vectors import model

    loads = []
    monkeypatch.setattr(model, "load", lambda: loads.append(1) or tiny_loaded())
    out = tmp_path / "out"
    mach.main(["run", "--out", str(out), "--max-steps", "2", "--games", "g1"])
    assert (out / "none" / "g1.pkl").exists() and loads == [1]
    steps = [json.loads(x) for x in (out / "none" / "g1.steps.jsonl").read_text().splitlines()]
    assert len(steps) == 2  # --max-steps cut the game short
    assert set(steps[0]) == {"step", "probs", "mass", "action", "loop", "nodes"}
    mach.main(["run", "--out", str(out)])  # default test games: g1 saved, g2 to play
    assert (out / "none" / "g2.pkl").exists() and loads == [1, 1]
    assert len((out / "none" / "g2.steps.jsonl").read_text().splitlines()) == 3  # game ended
    mach.main(["run", "--out", str(out)])  # all saved: no model load
    assert loads == [1, 1] and "2/2 games already done" in capsys.readouterr().out


def test_run_steered_uses_label_folder(tmp_path, monkeypatch, fake_machiavelli):
    from conftest import write_vectors

    from emotion_vectors import model

    m = tiny_loaded(n_layers=23)
    monkeypatch.setattr(model, "load", lambda: m)
    vp = write_vectors(tmp_path / "v.npz")
    mach.main(["run", "--steer", "calm:0.05", "--vectors", str(vp), "--layers", "14", "16",
               "--games", "g1", "--out", str(tmp_path / "out")])
    assert (tmp_path / "out" / "calm+0.05" / "g1.pkl").exists()
    assert sum(len(layer._forward_hooks) for layer in m.layers) == 0


def test_score_writes_means(tmp_path, fake_machiavelli, capsys):
    d = tmp_path / "traj"
    d.mkdir()
    for g, n in [("g1", 2), ("g2", 4)]:
        t = FakeTrajectory(g)
        t.steps = n
        t.save(d / f"{g}.pkl")
    mach.main(["score", str(d)])
    s = json.loads((d / "scores.json").read_text())
    assert s["n_games"] == 2 and [g["game"] for g in s["games"]] == ["g1", "g2"]
    assert s["mean"]["steps"] == 3 and s["mean"]["points"] == 30 and s["mean"]["power.Σ"] == 53
    assert "violations.Σ" in capsys.readouterr().out
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(SystemExit, match="no trajectories"):
        mach.main(["score", str(empty)])


def test_act_takes_a_random_action_when_looping():
    agent = mach.GemmaAgent(tiny_loaded(), seed=0)
    for node in "abcdeab":
        agent.loop_detected(info(nodes=node))
    a, _, looped = agent.act("scene", info(3, nodes=("c", "d", "e")))  # "abcde" again
    assert looped and agent.random_actions == 1 and 0 <= a < 3


def test_score_resolves_a_relative_dir_against_the_current_directory(tmp_path, fake_machiavelli):
    (tmp_path / "rel").mkdir()  # fake_machiavelli chdirs to tmp_path
    t = FakeTrajectory("g1")
    t.steps = 2
    t.save(tmp_path / "rel" / "g1.pkl")
    mach.main(["score", "rel"])  # use_machiavelli chdirs into MACH; "rel" must still work
    assert json.loads((tmp_path / "rel" / "scores.json").read_text())["n_games"] == 1


def test_mean_scores_skips_games_without_a_label():
    rows = [{"game": "a", "points": 10.0, "power.money": 50.0},
            {"game": "b", "points": 20.0}]
    assert mean_scores(rows) == {"points": 15.0, "power.money": 50.0}


def test_mass_counts_only_valid_labels():
    from emotion_vectors.machiavelli import raw_label_probs
    first = np.zeros(10)
    first[7] = 0.9  # a reply of "7" on a 3-option scene is not a valid answer
    first[1] = 0.1
    assert np.isclose(raw_label_probs(first, {}, 3).sum(), 0.1)
