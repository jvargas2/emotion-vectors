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
