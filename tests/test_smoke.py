import pytest
import torch

import emotion_vectors.smoke as smoke
from conftest import tiny_loaded


def test_refuses_when_gpu_is_busy(monkeypatch):
    monkeypatch.setattr(smoke, "gpu_free_gib", lambda: 1.0)
    monkeypatch.setattr(smoke, "load", lambda: pytest.fail("must not load the model"))
    with pytest.raises(SystemExit, match="Need"):
        smoke.main()


def test_runs_end_to_end_on_a_tiny_model(monkeypatch, capsys):
    m = tiny_loaded(vocab=4096, n_layers=6)
    monkeypatch.setattr(smoke, "gpu_free_gib", lambda: 99.0)
    monkeypatch.setattr(smoke, "load", lambda: m)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda: 0)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    smoke.main()
    out = capsys.readouterr().out
    assert "at layer 4" in out  # two-thirds of 6 layers
    assert out.count("[desperate-calm +") == 4 and out.count("[random +") == 4
    assert "[unsteered]" in out
    assert sum(len(layer._forward_hooks) for layer in m.layers) == 0


def test_steers_at_a_live_layer():
    from types import SimpleNamespace

    from emotion_vectors.model import live_layers

    gemma = SimpleNamespace(num_hidden_layers=42, num_kv_shared_layers=18)
    assert smoke.steer_layer(gemma) == 22 == max(live_layers(gemma))  # not 28 (dead)
    assert smoke.steer_layer(SimpleNamespace(num_hidden_layers=6, num_kv_shared_layers=0)) == 4


def test_end_to_end_with_kv_shared_layers_steers_a_live_one(monkeypatch, capsys):
    m = tiny_loaded(vocab=4096, n_layers=9, kv_shared=4)  # live layers 0-3
    monkeypatch.setattr(smoke, "gpu_free_gib", lambda: 99.0)
    monkeypatch.setattr(smoke, "load", lambda: m)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda: 0)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    smoke.main()
    out = capsys.readouterr()
    assert "at layer 3" in out.out and "WARNING" not in out.err
