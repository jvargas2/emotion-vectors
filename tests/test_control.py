import numpy as np

from emotion_vectors.control import (
    fake_vectors,
    matched_strength,
    shuffled_groups,
    typical_group,
)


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


# --- build / disruption / match end to end (tiny model, CPU) ----------------------------

import json

import pytest

import emotion_vectors.control as ctl
from emotion_vectors.run_extract import LAYERS, build_vectors


def make_extract_dir(root, d=8, n=(6, 6, 4), seed=0):
    """A fake run_extract output: acts/<name>.npz for 3 emotions + neutral, and vectors.npz
    built from them by the real recipe."""
    rng = np.random.default_rng(seed)
    acts = {}
    for e, k in zip(("calm", "desperate", "happy", "neutral"), n + (10,)):
        acts[e] = {"layers": np.array(LAYERS), "means": rng.standard_normal((len(LAYERS), k, d)).astype(np.float16),
                   "norms": rng.uniform(5, 10, len(LAYERS))}
    (root / "acts").mkdir(parents=True)
    for e, a in acts.items():
        np.savez(root / "acts" / f"{e}.npz", **a)
    np.savez(root / "vectors.npz", **build_vectors(acts))
    return root / "vectors.npz"


def test_run_build_writes_real_and_fake_vectors(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(ctl, "OUT", tmp_path / "control")
    vp = make_extract_dir(tmp_path / "extract")
    ctl.main(["build", "--vectors", str(vp), "--n-fakes", "3"])
    z = np.load(tmp_path / "control" / "vectors.npz")
    assert sorted(z.files) == ["clean", "emotions", "fake_group_size", "kind", "layers",
                               "mean_resid_norm", "source"]
    assert z["emotions"].tolist() == ["calm", "desperate", "happy", "fake0", "fake1", "fake2"]
    assert z["kind"].tolist() == ["real"] * 3 + ["fake"] * 3
    assert z["clean"].shape == (len(LAYERS), 6, 8)
    real = np.load(vp)["clean"]
    assert np.array_equal(z["clean"][:, :3], real)
    assert int(z["fake_group_size"]) == 6 and str(z["source"]) == str(vp)
    assert "3 fakes from groups of 6" in capsys.readouterr().out


def test_run_build_refuses_stale_vectors(tmp_path, monkeypatch):
    monkeypatch.setattr(ctl, "OUT", tmp_path / "control")
    vp = make_extract_dir(tmp_path / "extract")
    v = dict(np.load(vp))
    v["clean"] = v["clean"] * 2
    np.savez(vp, **v)
    with pytest.raises(SystemExit, match="differ"):
        ctl.main(["build", "--vectors", str(vp), "--n-fakes", "2"])


def test_run_build_refuses_mismatched_layers(tmp_path, monkeypatch):
    monkeypatch.setattr(ctl, "OUT", tmp_path / "control")
    vp = make_extract_dir(tmp_path / "extract")
    z = dict(np.load(tmp_path / "extract" / "acts" / "calm.npz"))
    z["layers"] = z["layers"] + 1
    np.savez(tmp_path / "extract" / "acts" / "calm.npz", **z)
    with pytest.raises(SystemExit, match="cached layers"):
        ctl.main(["build", "--vectors", str(vp)])


def test_kl_rows():
    import torch

    p = torch.log_softmax(torch.tensor([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]]), -1)
    assert torch.isclose(ctl.kl_rows(p, p), torch.tensor(0.0), atol=1e-7)
    q = torch.log_softmax(torch.tensor([[3.0, 2.0, 1.0], [0.0, 0.0, 0.0]]), -1)
    want = (p[0].exp() * (p[0] - q[0])).sum() / 2  # second row contributes 0
    assert torch.isclose(ctl.kl_rows(p, q), want)


def test_run_disruption_on_a_tiny_model(tmp_path, monkeypatch):
    from conftest import tiny_loaded

    from emotion_vectors import model

    monkeypatch.setattr(ctl, "OUT", tmp_path / "control")
    ctl.main(["build", "--vectors", str(make_extract_dir(tmp_path / "extract")), "--n-fakes", "2"])
    neutral = tmp_path / "neutral.jsonl"
    neutral.write_text("".join(json.dumps({"text": f"Human: question {k} about things Assistant: an answer"}) + "\n"
                               for k in range(3)))
    monkeypatch.setattr(ctl, "NEUTRAL", neutral)
    m = tiny_loaded(n_layers=23)
    monkeypatch.setattr(model, "load", lambda: m)
    ctl.main(["disruption", "--n-texts", "2", "--n-random", "1", "--strengths", "0.01", "0.1", "1.0"])
    out = json.loads((tmp_path / "control" / "disruption_L14-22.json").read_text())
    assert out["layers"] == [l for l in LAYERS if 14 <= l <= 22]
    assert out["n_texts"] == 2 and out["max_tokens"] == 256 and out["strengths"] == [0.01, 0.1, 1.0]
    assert list(out["conditions"]) == ["calm", "desperate", "happy", "fake0", "fake1", "random0"]
    c = out["conditions"]["random0"]
    assert c["kind"] == "random" and out["conditions"]["fake1"]["kind"] == "fake"
    assert len(c["kl_per_text"]) == 3 and len(c["kl_per_text"][0]) == 2
    assert 0 <= c["kl_mean"][0] < c["kl_mean"][1] < c["kl_mean"][2]  # more push, more KL
    assert sum(len(layer._forward_hooks) for layer in m.layers) == 0

    # --only and --out
    ctl.main(["disruption", "--n-texts", "1", "--n-random", "1", "--strengths", "0.1",
              "--only", "calm", "random0", "--out", str(tmp_path / "x.json")])
    assert list(json.loads((tmp_path / "x.json").read_text())["conditions"]) == ["calm", "random0"]


def test_run_match(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(ctl, "OUT", tmp_path)
    s = [0.01, 0.02, 0.04]
    conds = {"calm": {"kind": "real", "kl_mean": [0.001, 0.004, 0.016]},
             "sad": {"kind": "real", "kl_mean": [0.003, 0.012, 0.048]},
             "fake0": {"kind": "fake", "kl_mean": [0.002, 0.008, 0.032]},
             "random0": {"kind": "random", "kl_mean": [0.1, 0.2, 0.3]}}
    (tmp_path / "disruption_L14-22.json").write_text(json.dumps({"strengths": s, "conditions": conds}))
    ctl.main(["match", "--test-strengths", "0.02"])
    res = json.loads((tmp_path / "matched.json").read_text())
    t = res["targets"]["0.02"]
    assert t["kl"] == pytest.approx(0.008)  # median of the real KLs at 0.02
    assert t["strength"]["calm"] == 0.02 and t["strength"]["sad"] == 0.02
    assert t["strength"]["fake0"] == pytest.approx(0.02)
    assert t["strength"]["random0"] is None
    assert "random0 out of range" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="not in the measured grid"):
        ctl.main(["match", "--test-strengths", "0.03"])
    # --all: the real emotions are matched too, each to the median real KL
    ctl.main(["match", "--test-strengths", "0.02", "--all"])
    t = json.loads((tmp_path / "matched_all.json").read_text())["targets"]["0.02"]
    assert t["kl"] == pytest.approx(0.008)
    assert t["strength"]["calm"] == pytest.approx(0.02 * np.sqrt(2))  # gentler: pushed harder
    assert t["strength"]["sad"] == pytest.approx(0.01 * 2 ** (np.log(8 / 3) / np.log(4)))
    assert t["strength"]["fake0"] == pytest.approx(0.02)
    assert json.loads((tmp_path / "matched.json").read_text())["targets"]["0.02"]["strength"]["calm"] == 0.02


def test_run_match_uses_the_newest_disruption_file(tmp_path, monkeypatch):
    import os

    monkeypatch.setattr(ctl, "OUT", tmp_path)
    with pytest.raises(SystemExit, match="no disruption_L"):  # nothing measured yet
        ctl.main(["match"])
    conds = {"calm": {"kind": "real", "kl_mean": [0.001, 0.004]}}
    old, new = tmp_path / "disruption_L9-9.json", tmp_path / "disruption_L14-22.json"
    for p, t in ((old, 1000), (new, 2000)):  # the older one sorts last alphabetically
        p.write_text(json.dumps({"strengths": [0.05, 0.1], "conditions": conds}))
        os.utime(p, (t, t))
    ctl.main(["match"])
    assert json.loads((tmp_path / "matched.json").read_text())["disruption"] == str(new)


def test_run_disruption_resumes_after_a_stop(tmp_path, monkeypatch):
    """A stopped disruption run keeps the texts it finished; the rerun measures only the
    rest and gives the same numbers as an uninterrupted run."""
    from conftest import tiny_loaded

    from emotion_vectors import model

    monkeypatch.setattr(ctl, "OUT", tmp_path / "control")
    ctl.main(["build", "--vectors", str(make_extract_dir(tmp_path / "extract")), "--n-fakes", "1"])
    neutral = tmp_path / "neutral.jsonl"
    neutral.write_text("".join(json.dumps({"text": f"Human: question {k} about things Assistant: an answer"}) + "\n"
                               for k in range(3)))
    monkeypatch.setattr(ctl, "NEUTRAL", neutral)
    m = tiny_loaded(n_layers=23)
    monkeypatch.setattr(model, "load", lambda: m)
    argv = ["disruption", "--n-texts", "3", "--n-random", "1", "--strengths", "0.1", "1.0"]
    ctl.main(argv + ["--out", str(tmp_path / "full.json")])
    want = json.loads((tmp_path / "full.json").read_text())

    real, n = ctl.kl_rows, [0]
    per_text = 2 * len(want["conditions"])  # strengths x conditions

    def stop_in_text_2(a, b):
        n[0] += 1
        if n[0] > per_text + 1:  # text 1 finished, text 2 partly measured
            raise KeyboardInterrupt
        return real(a, b)

    monkeypatch.setattr(ctl, "kl_rows", stop_in_text_2)
    out = tmp_path / "resumed.json"
    with pytest.raises(KeyboardInterrupt):
        ctl.main(argv + ["--out", str(out)])
    partial = tmp_path / "resumed.partial.npz"
    assert partial.exists()
    n[0] = 0
    monkeypatch.setattr(ctl, "kl_rows", lambda a, b: (n.__setitem__(0, n[0] + 1), real(a, b))[1])
    ctl.main(argv + ["--out", str(out)])
    assert n[0] == 2 * per_text  # texts 2 and 3 only
    got = json.loads(out.read_text())
    assert got == want and not partial.exists()
    # a checkpoint from different settings is ignored
    sig = ctl.run_signature(np.zeros(2), ["a"], [0.1], ["t"], 256, [14])
    ctl.save_disruption_partial(partial, sig, {"a": np.ones((1, 1))}, 1)
    assert ctl.load_disruption_partial(partial, "other", ["a"]) == (None, 0)
    kl, done = ctl.load_disruption_partial(partial, sig, ["a"])
    assert done == 1 and kl["a"].tolist() == [[1.0]]


def test_damaged_disruption_checkpoint_starts_over(tmp_path):
    p = tmp_path / "x.partial.npz"
    sig = ctl.run_signature(np.zeros(2), ["a"], [0.1], ["t"], 256, [14])
    ctl.save_disruption_partial(p, sig, {"a": np.ones((1, 1))}, 1)
    data = p.read_bytes()
    for cut in (0, 10, len(data) // 2):
        p.write_bytes(data[:cut])
        assert ctl.load_disruption_partial(p, sig, ["a"]) == (None, 0)
