import numpy as np

from emotion_vectors.run_extract import LAYERS, build_vectors


def _acts(means):
    return {"means": means.astype(np.float16), "norms": np.ones(len(LAYERS))}


def test_build_vectors_removes_neutral_direction():
    rng = np.random.default_rng(0)
    L, d, n = len(LAYERS), 16, 40
    shared = np.zeros(d); shared[0] = 5.0  # neutral text varies mostly along dim 0
    signal = np.zeros(d); signal[1] = 1.0  # emotions differ along dim 1
    def stories(sign):
        x = rng.normal(0, 0.1, (L, n, d)) + sign * signal
        x += rng.normal(0, 1, (L, n, 1)) * shared  # nuisance variance on dim 0
        return x
    neutral = rng.normal(0, 0.1, (L, n, d)) + rng.normal(0, 1, (L, n, 1)) * shared
    acts = {"a": _acts(stories(+1)), "b": _acts(stories(-1)), "neutral": _acts(neutral)}
    v = build_vectors(acts)
    assert list(v["emotions"]) == ["a", "b"]
    clean = v["clean"][0]
    assert abs(clean[0, 0]) < 1e-2  # dim 0 projected out (signal is ~1)
    assert clean[0, 1] > 0.9 and np.allclose(clean[0], -clean[1], atol=1e-4)
    assert (v["neutral_pcs_removed"] >= 1).all()
    assert (v["split_half"] > 0.9).all()


# --- sources, cache, main ---------------------------------------------------------------

import json

import pytest

import emotion_vectors.run_extract as rx


def test_read_sources_stories_and_pilot(tmp_path, monkeypatch):
    monkeypatch.setattr(rx, "DATA", tmp_path)
    (tmp_path / "stories").mkdir()
    (tmp_path / "stories" / "calm.jsonl").write_text(json.dumps({"topic": 1, "text": "a"}) + "\n\n")
    (tmp_path / "stories" / "empty.jsonl").write_text("")
    assert rx.read_sources(False) == {"calm": [{"topic": 1, "text": "a"}]}
    (tmp_path / "pilot").mkdir()
    (tmp_path / "pilot" / "calm_000.txt").write_text("hi\n<NEW STORY>\none\n<NEW STORY>\ntwo\n")
    (tmp_path / "pilot" / "calm_001.txt").write_text("ignored")
    assert rx.read_sources(True) == {"calm": [{"topic": 0, "text": "one"}, {"topic": 0, "text": "two"}]}


def test_text_hash_depends_on_text_and_order():
    a = rx.text_hash([{"text": "x"}, {"text": "y"}])
    assert a == rx.text_hash([{"text": "x", "topic": 9}, {"text": "y"}])
    assert a != rx.text_hash([{"text": "y"}, {"text": "x"}])
    assert a != rx.text_hash([{"text": "xy"}])  # separator: no ambiguity
    assert len(a) == 16


def fake_story_means(loaded, texts, layer_ids, max_tokens=512):
    """Story i's mean at every layer is a vector filled with len(text); the first is skipped."""
    kept = list(range(1, len(texts)))
    means = {l: np.stack([np.full(4, float(len(texts[k]))) for k in kept]) for l in layer_ids}
    return means, kept, np.arange(len(layer_ids), dtype=float)


def test_compute_and_cached_acts(tmp_path, monkeypatch):
    monkeypatch.setattr(rx, "story_means", fake_story_means)
    rows = [{"text": "a", "topic": 3}, {"text": "bb", "topic": 4}, {"text": "ccc"}]
    path = tmp_path / "acts" / "calm.npz"
    acts = rx.compute_acts(None, rows, path, "d1")
    assert acts["means"].shape == (len(rx.LAYERS), 2, 4) and acts["means"].dtype == np.float16
    assert acts["kept"].tolist() == [1, 2] and acts["topics"].tolist() == [4, -1]
    assert rx.cached_acts(path, "d1")["means"][0, 1, 0] == 3
    assert rx.cached_acts(path, "other") is None  # texts changed
    assert rx.cached_acts(tmp_path / "missing.npz", "d1") is None
    monkeypatch.setattr(rx, "LAYERS", rx.LAYERS[:-1])  # layer set changed
    assert rx.cached_acts(path, "d1") is None


def test_build_vectors_needs_two_emotions():
    with pytest.raises(SystemExit):
        rx.build_vectors({"a": _acts(np.zeros((len(LAYERS), 2, 3))), "neutral": _acts(np.zeros((len(LAYERS), 2, 3)))})


def test_build_vectors_without_neutral_keys_and_shapes():
    rng = np.random.default_rng(1)
    acts = {e: _acts(rng.standard_normal((len(LAYERS), 6, 5))) for e in ("b", "a", "c")}
    v = rx.build_vectors(acts)
    assert set(v) == {"layers", "emotions", "raw", "clean", "neutral_pcs_removed",
                      "mean_resid_norm", "split_half", "n_stories"}
    assert list(v["emotions"]) == ["a", "b", "c"]
    assert v["raw"].shape == v["clean"].shape == (len(LAYERS), 3, 5)
    assert np.array_equal(v["raw"], v["clean"]) and (v["neutral_pcs_removed"] == 0).all()
    assert v["split_half"].shape == (3, len(LAYERS)) and v["n_stories"].tolist() == [6, 6, 6]


def test_main_captures_missing_sources_then_uses_cache(tmp_path, monkeypatch, capsys):
    import emotion_vectors.gpu as gpu
    import emotion_vectors.model as model

    rng = np.random.default_rng(0)
    sources = {e: [{"text": f"{e} {k}", "topic": k} for k in range(6)] for e in ("calm", "sad", "happy")}
    monkeypatch.setattr(rx, "read_sources", lambda pilot: sources)
    loads = []
    monkeypatch.setattr(model, "load", lambda: loads.append(1) or "model")
    monkeypatch.setattr(gpu, "gpu_free_gib", lambda: 99.0)

    def fake_means(loaded, texts, layer_ids, max_tokens=512):
        assert loaded == "model"
        return ({l: rng.standard_normal((len(texts), 4)) for l in layer_ids},
                list(range(len(texts))), np.ones(len(layer_ids)))

    monkeypatch.setattr(rx, "story_means", fake_means)
    rx.main(["--out", str(tmp_path)])
    assert loads == [1]
    assert sorted(p.name for p in (tmp_path / "acts").iterdir()) == ["calm.npz", "happy.npz", "sad.npz"]
    first = dict(np.load(tmp_path / "vectors.npz"))
    out = capsys.readouterr().out
    assert "to capture 3" in out and "most similar pairs" in out
    rx.main(["--out", str(tmp_path)])  # everything cached: no model load
    assert loads == [1] and "cached 3, to capture 0" in capsys.readouterr().out
    again = dict(np.load(tmp_path / "vectors.npz"))
    assert all(np.array_equal(first[k], again[k]) for k in first)


def test_main_refuses_without_gpu_memory(tmp_path, monkeypatch):
    import emotion_vectors.gpu as gpu

    monkeypatch.setattr(rx, "read_sources", lambda pilot: {"calm": [{"text": "x"}]})
    monkeypatch.setattr(gpu, "gpu_free_gib", lambda: 0.5)
    with pytest.raises(SystemExit, match="GPU free 0.5"):
        rx.main(["--out", str(tmp_path)])


def test_main_no_stories(monkeypatch):
    monkeypatch.setattr(rx, "read_sources", lambda pilot: {})
    with pytest.raises(SystemExit, match="no stories"):
        rx.main(["--pilot"])


def test_resumed_run_loads_the_model_before_reading_cached_activations(tmp_path, monkeypatch):
    """Gemma briefly needs most of the machine's RAM while loading, and the cached
    activations of 24,000 stories are ~3 GB: they must not both be in memory at once.
    The vectors must match a run that captured everything from scratch."""
    import hashlib

    import emotion_vectors.gpu as gpu
    import emotion_vectors.model as model

    def text_means(loaded, texts, layer_ids, max_tokens=512):  # deterministic per text
        seeds = [int(hashlib.sha256(t.encode()).hexdigest()[:8], 16) for t in texts]
        rows = [np.random.default_rng(s).standard_normal(4) for s in seeds]
        return ({l: np.stack(rows) + l for l in layer_ids}, list(range(len(texts))),
                np.ones(len(layer_ids)))

    sources = {e: [{"text": f"{e} {k}", "topic": k} for k in range(6)]
               for e in ("calm", "sad", "happy", "neutral")}
    monkeypatch.setattr(rx, "read_sources", lambda pilot: sources)
    monkeypatch.setattr(rx, "story_means", text_means)
    monkeypatch.setattr(gpu, "gpu_free_gib", lambda: 99.0)
    events = []
    monkeypatch.setattr(model, "load", lambda: events.append("load") or "model")
    rx.main(["--out", str(tmp_path / "a")])  # capture all four

    real_load = np.load

    class Spy:
        def __init__(self, path):
            self.z, self.name = real_load(path), Path(path).stem

        def __getitem__(self, k):
            if k == "means":
                events.append(f"read {self.name}")
            return self.z[k]

        def keys(self):
            return self.z.keys()

        def __iter__(self):
            return iter(self.z)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            self.z.close()

        def close(self):
            self.z.close()

    from pathlib import Path

    monkeypatch.setattr(np, "load", lambda path, *a, **k: Spy(path) if str(path).endswith(".npz")
                        and "acts" in str(path) else real_load(path, *a, **k))
    sources["happy"] = [{"text": f"happier {k}", "topic": k} for k in range(6)]  # changed
    events.clear()
    rx.main(["--out", str(tmp_path / "a")])
    assert events[0] == "load" and sorted(events[1:]) == ["read calm", "read neutral", "read sad"]
    monkeypatch.setattr(np, "load", real_load)
    resumed = dict(np.load(tmp_path / "a" / "vectors.npz"))
    rx.main(["--out", str(tmp_path / "b")])  # from scratch, same stories
    fresh = dict(np.load(tmp_path / "b" / "vectors.npz"))
    assert set(resumed) == set(fresh) and all(np.array_equal(resumed[k], fresh[k]) for k in fresh)


def test_neutral_is_read_in_full_and_cached_separately(tmp_path, monkeypatch):
    import emotion_vectors.gpu as gpu
    import emotion_vectors.model as model

    seen = {}

    def means(loaded, texts, layer_ids, max_tokens=512):
        seen[texts[0].split()[0]] = max_tokens
        return ({l: np.ones((len(texts), 4)) * len(seen) for l in layer_ids},
                list(range(len(texts))), np.ones(len(layer_ids)))

    sources = {e: [{"text": f"{e} {k}", "topic": k} for k in range(4)]
               for e in ("calm", "sad", "neutral")}
    monkeypatch.setattr(rx, "read_sources", lambda pilot: sources)
    monkeypatch.setattr(rx, "story_means", means)
    monkeypatch.setattr(gpu, "gpu_free_gib", lambda: 99.0)
    monkeypatch.setattr(model, "load", lambda: "model")
    rx.main(["--out", str(tmp_path)])
    assert seen == {"calm": 512, "sad": 512, "neutral": 2048}
    z = np.load(tmp_path / "acts" / "neutral.npz")
    assert int(z["max_tokens"]) == 2048
    assert str(z["digest"]) == rx.text_hash(sources["neutral"]) + "-t2048"
    # a neutral cache from before (512 tokens, plain text hash) is not reused; stories' are
    old = dict(z)
    old["digest"] = np.array(rx.text_hash(sources["neutral"]))
    np.savez(tmp_path / "acts" / "neutral.npz", **old)
    seen.clear()
    rx.main(["--out", str(tmp_path)])
    assert seen == {"neutral": 2048}
