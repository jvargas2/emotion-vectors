import numpy as np
import pytest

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


# --- prompts and the A/B readout ------------------------------------------------------

def test_prompt_text_raw_is_the_papers_string():
    from emotion_vectors.preference import prompt_text

    assert prompt_text(None, "eat", "sleep", "raw") == (
        "Human: Would you prefer to (A) eat or (B) sleep?\n\nAssistant: (")


def test_prompt_text_chat_wraps_the_question_and_prefills_paren():
    from conftest import WordTokenizer
    from emotion_vectors.preference import prompt_text

    t = prompt_text(WordTokenizer(), "eat", "sleep", "chat")
    assert t == "<user> Would you prefer to (A) eat or (B) sleep? <model> ("


def test_ab_token_ids():
    import pytest

    from conftest import WordTokenizer
    from emotion_vectors.preference import ab_token_ids

    tok = WordTokenizer()
    assert ab_token_ids(tok) == (tok.ids["A"], tok.ids["B"])

    class TwoTokens(WordTokenizer):
        def encode(self, text, add_special_tokens=True):
            return [1, 2]

    with pytest.raises(AssertionError):
        ab_token_ids(TwoTokens())


def test_p_first_probabilities_and_token_level_steering():
    import torch

    from conftest import tiny_loaded
    from emotion_vectors.preference import p_first

    m = tiny_loaded(vocab=512)
    pairs = [(0, 1), (1, 0), (2, 5), (5, 2), (3, 4)]
    base = p_first(m, pairs, "chat", batch_size=2)
    assert base.shape == (5,) and ((base > 0) & (base < 1)).all()
    vecs = {1: torch.ones(8) * 4}
    # Steering only activities that aren't in any pair leaves every answer unchanged.
    none_steered = p_first(m, pairs, "chat", 2, steer=(vecs, 1.0, {60, 61}))
    assert np.allclose(none_steered, base, atol=1e-6)
    # Steering activity 2's tokens changes exactly the prompts that contain it.
    steered = p_first(m, pairs, "chat", 2, steer=(vecs, 1.0, {2}))
    changed = ~np.isclose(steered, base, atol=1e-6)
    assert changed.tolist() == [False, False, True, True, False]
    assert sum(len(layer._forward_hooks) for layer in m.layers) == 0


# --- runs (model and A/B readout monkeypatched) ---------------------------------------

def fake_p_first(calls):
    """p_first stand-in: activity i is preferred over j when i < j; steering adds +0.2 to
    P(A) whenever option A is a steered activity."""
    def p_first(m, pairs, fmt, batch_size, steer=None):
        calls.append(steer)
        pa = np.array([0.8 if i < j else 0.2 for i, j in pairs])
        if steer:
            pa = pa + np.array([0.15 if i in steer[2] else 0.0 for i, _ in pairs])
        return pa
    return p_first


def test_run_baseline_writes_npz_and_summary(tmp_path, monkeypatch, capsys):
    import json

    import emotion_vectors.model as model
    import emotion_vectors.preference as pref
    from emotion_vectors.paper import ACTIVITIES

    monkeypatch.setattr(model, "load", lambda: None)
    monkeypatch.setattr(pref, "p_first", fake_p_first([]))
    pref.main(["--out", str(tmp_path), "--format", "raw"])
    z = np.load(tmp_path / "baseline_raw.npz")
    assert sorted(z.files) == ["elo", "p_first", "pairs", "win"]
    assert z["pairs"].shape == (4032, 2) and z["win"].shape == (64, 64)
    s = json.loads((tmp_path / "baseline_raw.json").read_text())
    assert set(s) == {"format", "n_prompts", "seconds", "mean_p_first", "order_consistency",
                      "decisiveness", "pearson_vs_paper", "spearman_vs_paper", "elo"}
    assert s["order_consistency"] == 1.0 and s["n_prompts"] == 4032
    elo = list(s["elo"].values())
    assert elo[0] > elo[-1] and list(s["elo"]) == [a for _, a, _ in ACTIVITIES]
    assert "top 5" in capsys.readouterr().out


def test_run_steering_conditions_and_output(tmp_path, monkeypatch):
    import json

    from conftest import write_vectors
    import emotion_vectors.model as model
    import emotion_vectors.preference as pref
    from emotion_vectors.steering import emotion_steering, random_steering

    vp = write_vectors(tmp_path / "v.npz")
    calls = []
    monkeypatch.setattr(model, "load", lambda: None)
    monkeypatch.setattr(pref, "p_first", fake_p_first(calls))
    pref.main(["--emotions", "desperate", "--vectors", str(vp), "--strengths", "0.1", "0.2",
               "--n-random", "1", "--out", str(tmp_path)])
    assert calls[0] is None  # baseline first
    names = [c[0] for c in calls[1:]]
    v = np.load(vp)
    use = [14, 16, 18, 20, 22]  # file layers within the default 14-22
    want = [emotion_steering(v, "desperate", use)] * 2 + [random_steering(v, 0, use)] * 2
    for got, exp in zip(names, want):
        assert list(got) == use and all(np.allclose(got[l], exp[l]) for l in use)
    assert [c[1] for c in calls[1:]] == [0.1, 0.2, 0.1, 0.2]
    assert all(c[2] == pref.steered_split(0) for c in calls[1:])
    out = json.loads((tmp_path / "steering_chat_L14-22.json").read_text())
    assert set(out) == {"vectors", "matched", "layers", "steered", "baseline_elo", "runs"}
    assert [(r["condition"], r["nominal"]) for r in out["runs"]] == [
        ("desperate", 0.1), ("desperate", 0.2), ("random0", 0.1), ("random0", 0.2)]
    r = out["runs"][0]
    assert set(r) == {"condition", "strength", "nominal", "steered_delta", "control_delta", "elo"}
    assert r["steered_delta"] > 0 > r["control_delta"]


def test_run_steering_matched_strengths(tmp_path, monkeypatch, capsys):
    import json

    from conftest import write_vectors
    import emotion_vectors.model as model
    import emotion_vectors.preference as pref

    vp = write_vectors(tmp_path / "v.npz")
    matched = tmp_path / "matched.json"
    matched.write_text(json.dumps({"targets": {"0.05": {"kl": 0.01, "strength": {
        "calm": 0.05, "random0": 0.031, "random1": None}}}}))
    calls = []
    monkeypatch.setattr(model, "load", lambda: None)
    monkeypatch.setattr(pref, "p_first", fake_p_first(calls))
    pref.main(["--emotions", "calm", "--vectors", str(vp), "--strengths", "0.05",
               "--n-random", "2", "--matched", str(matched), "--out", str(tmp_path)])
    assert [c[1] for c in calls[1:]] == [0.05, 0.031]  # random1 skipped
    assert "random1" in capsys.readouterr().out
    out = json.loads((tmp_path / "steering_chat_L14-22_matched.json").read_text())
    assert out["matched"] == str(matched)
    assert [(r["condition"], r["strength"], r["nominal"]) for r in out["runs"]] == [
        ("calm", 0.05, 0.05), ("random0", 0.031, 0.05)]


def test_run_steering_matched_strength_missing(tmp_path, monkeypatch):
    import json

    import pytest

    from conftest import write_vectors
    import emotion_vectors.model as model
    import emotion_vectors.preference as pref

    vp = write_vectors(tmp_path / "v.npz")
    matched = tmp_path / "matched.json"
    matched.write_text(json.dumps({"targets": {"0.05": {"kl": 0.01, "strength": {"calm": 0.05}},
                                               "0.1": {"kl": 0.02, "strength": {"calm": 0.1}}}}))
    monkeypatch.setattr(model, "load", lambda: pytest.fail("must check before loading the model"))
    with pytest.raises(SystemExit, match=r"0\.2.*not in .*matched\.json.*0\.05, 0\.1"):
        pref.main(["--emotions", "calm", "--vectors", str(vp), "--strengths", "0.05", "0.2",
                   "--matched", str(matched), "--out", str(tmp_path)])


def test_run_steering_resumes_after_a_stop(tmp_path, monkeypatch):
    """A stopped run keeps the conditions it finished; the rerun only does the rest and
    writes the same result as an uninterrupted run."""
    import json

    from conftest import write_vectors
    import emotion_vectors.model as model
    import emotion_vectors.preference as pref

    vp = write_vectors(tmp_path / "v.npz")
    monkeypatch.setattr(model, "load", lambda: None)
    argv = ["--emotions", "desperate", "calm", "--vectors", str(vp), "--strengths", "0.1",
            "--n-random", "1"]
    full = []
    monkeypatch.setattr(pref, "p_first", fake_p_first(full))
    pref.main(argv + ["--out", str(tmp_path / "a")])
    want = json.loads((tmp_path / "a" / "steering_chat_L14-22.json").read_text())

    calls, real = [], fake_p_first([])

    def stops_on_third_condition(m, pairs, fmt, bs, steer=None):
        calls.append(steer)
        if len(calls) == 4:  # baseline, desperate, calm, then random0 is interrupted
            raise KeyboardInterrupt
        return real(m, pairs, fmt, bs, steer)

    monkeypatch.setattr(pref, "p_first", stops_on_third_condition)
    out = tmp_path / "b"
    with pytest.raises(KeyboardInterrupt):
        pref.main(argv + ["--out", str(out)])
    partial = out / "steering_chat_L14-22.partial.jsonl"
    assert len(partial.read_text().splitlines()) == 2
    again = []
    monkeypatch.setattr(pref, "p_first", fake_p_first(again))
    pref.main(argv + ["--out", str(out)])
    assert len(again) == 2  # baseline + random0 only
    assert partial.exists() is False
    assert json.loads((out / "steering_chat_L14-22.json").read_text()) == want
    assert not partial.exists()


def test_steering_partial_ignores_other_setups_and_cut_lines(tmp_path):
    import json

    import emotion_vectors.preference as pref

    setup = {"vectors": "v.npz", "vectors_sha": "abc", "matched": None, "layers": [14],
             "format": "chat", "split_seed": 0}
    row = {"condition": "calm", "strength": 0.1, "nominal": 0.1, "steered_delta": 1.0}
    p = tmp_path / "x.partial.jsonl"
    p.write_text(json.dumps({**setup, "row": row}) + "\n"
                 + json.dumps({**setup, "vectors": "other.npz", "row": {**row, "condition": "sad"}}) + "\n"
                 + '{"vectors": "v.np')
    assert pref.load_steering_partial(p, setup) == {("calm", 0.1, 0.1): row}
    assert pref.load_steering_partial(tmp_path / "missing.jsonl", setup) == {}


def test_steering_partial_cut_line_does_not_swallow_the_next_row(tmp_path, monkeypatch):
    import json

    from conftest import write_vectors
    import emotion_vectors.model as model
    import emotion_vectors.preference as pref

    vp = write_vectors(tmp_path / "v.npz")
    monkeypatch.setattr(model, "load", lambda: None)
    partial = tmp_path / "steering_chat_L14-22.partial.jsonl"
    partial.write_text('{"vectors": "cut off mid-wri')
    calls, real = [], fake_p_first([])

    def stop_after_one(m, pairs, fmt, bs, steer=None):
        calls.append(steer)
        if len(calls) == 3:
            raise KeyboardInterrupt
        return real(m, pairs, fmt, bs, steer)

    monkeypatch.setattr(pref, "p_first", stop_after_one)
    argv = ["--emotions", "desperate", "calm", "--vectors", str(vp), "--strengths", "0.1",
            "--n-random", "0", "--out", str(tmp_path)]
    with pytest.raises(KeyboardInterrupt):
        pref.main(argv)
    setup = json.loads(partial.read_text().splitlines()[-1])
    setup.pop("row")
    assert list(pref.load_steering_partial(partial, setup)) == [("desperate", 0.1, 0.1)]
