from types import SimpleNamespace

import pytest
import torch

from conftest import layer_outputs_by_hand, tiny_loaded
from emotion_vectors.model import (capture, live_layers, steer, steer_layers, steering_vector,
                                   warn_dead_layers, _run_on_cpu)


def test_live_layers_stop_before_kv_shared():
    # Gemma-4-E4B: 42 layers, last 18 reuse earlier keys/values -> steering 23+ is dead
    assert live_layers(SimpleNamespace(num_hidden_layers=42, num_kv_shared_layers=18)) == list(range(23))
    assert live_layers(SimpleNamespace(num_hidden_layers=10, num_kv_shared_layers=0)) == list(range(10))
    assert live_layers(SimpleNamespace(num_hidden_layers=5)) == list(range(5))


def n_hooks(loaded):
    return sum(len(layer._forward_hooks) for layer in loaded.layers)


def test_loaded_properties(loaded):
    assert loaded.n_layers == 4
    assert loaded.device == torch.device("cpu")


def test_capture_returns_each_layers_output_and_removes_hooks(loaded):
    ids = torch.tensor([[1, 2, 3, 4, 5]])
    with torch.no_grad():
        want = layer_outputs_by_hand(loaded, ids)
        with capture(loaded, [1, 3]) as store:
            loaded.model(input_ids=ids)
    assert sorted(store) == [1, 3]
    for i in (1, 3):
        assert store[i].dtype == torch.float32 and store[i].shape == (1, 5, 8)
        assert torch.allclose(store[i], want[i])
    assert n_hooks(loaded) == 0


def test_capture_handles_plain_tensor_outputs():
    m = tiny_loaded(tuple_out=False)
    ids = torch.tensor([[3, 4]])
    with torch.no_grad(), capture(m, [0]) as store:
        m.model(input_ids=ids)
    assert store[0].shape == (1, 2, 8)


def test_capture_removes_hooks_after_an_error(loaded):
    with pytest.raises(RuntimeError):
        with capture(loaded, [0, 1]):
            raise RuntimeError("boom")
    assert n_hooks(loaded) == 0


# Values that bf16 represents exactly, so the steered output can be checked exactly.
VEC = torch.tensor([1.0, -2.0, 0.5, 0.0, 4.0, 0.25, -1.0, 3.0])


def test_steer_adds_scale_times_vector_at_every_position(loaded):
    ids = torch.tensor([[1, 2, 3]])
    with torch.no_grad():
        with capture(loaded, [2]) as plain:
            loaded.model(input_ids=ids)
        base = plain[2].clone()
        # steer registers after capture, so capture sees the steered output
        with steer(loaded, 2, VEC, 0.5), capture(loaded, [2]) as store:
            loaded.model(input_ids=ids)
    assert torch.allclose(store[2] - base, (0.5 * VEC).expand(1, 3, 8), atol=1e-6)
    assert n_hooks(loaded) == 0


def test_steer_plain_tensor_outputs():
    m = tiny_loaded(tuple_out=False)
    ids = torch.tensor([[1, 2]])
    with torch.no_grad():
        base = m.model(input_ids=ids).logits
        with steer(m, 0, VEC, 0.0):
            same = m.model(input_ids=ids).logits
        with steer(m, 0, VEC, 1.0):
            moved = m.model(input_ids=ids).logits
    assert torch.allclose(base, same) and not torch.allclose(base, moved)


def test_steer_layers_every_position_then_masked(loaded):
    ids = torch.tensor([[1, 2, 3], [4, 5, 6]])
    with torch.no_grad():
        with capture(loaded, [0, 1]) as plain:
            loaded.model(input_ids=ids)
        base0 = plain[0].clone()
        vecs = {0: VEC, 1: -VEC}
        # Unmasked: layer 0's output moves by exactly 2 * VEC everywhere.
        with steer_layers(loaded, vecs, 2.0), capture(loaded, [0]) as store:
            loaded.model(input_ids=ids)
        assert torch.allclose(store[0] - base0, (2 * VEC).expand(2, 3, 8), atol=1e-6)
        # Masked: only the chosen positions move.
        mask = torch.tensor([[0, 1, 0], [1, 1, 0]])
        with steer_layers(loaded, vecs, 2.0, mask=mask), capture(loaded, [0]) as store:
            loaded.model(input_ids=ids)
        diff = store[0] - base0
        assert torch.allclose(diff, mask[..., None] * 2 * VEC, atol=1e-6)
    assert n_hooks(loaded) == 0


def test_steer_layers_mask_can_change_between_passes(loaded):
    ids = torch.tensor([[1, 2]])
    with torch.no_grad():
        with capture(loaded, [0]) as plain:
            loaded.model(input_ids=ids)
        base = plain[0].clone()
        with steer_layers(loaded, {0: VEC}, 1.0, mask=torch.tensor([[1, 0]])) as state:
            with capture(loaded, [0]) as store:
                loaded.model(input_ids=ids)
                first = store[0] - base
                state["mask"] = torch.tensor([[0, 1]])
                loaded.model(input_ids=ids)
                second = store[0] - base
    assert torch.allclose(first[0, 0], VEC) and torch.allclose(first[0, 1], torch.zeros(8))
    assert torch.allclose(second[0, 0], torch.zeros(8)) and torch.allclose(second[0, 1], VEC)


def test_steer_layers_plain_tensor_outputs():
    m = tiny_loaded(tuple_out=False)
    ids = torch.tensor([[1, 2]])
    with torch.no_grad():
        base = m.model(input_ids=ids).logits
        with steer_layers(m, {1: VEC}, 1.0):
            moved = m.model(input_ids=ids).logits
    assert not torch.allclose(base, moved)


def test_steering_dead_layers_warns(capsys):
    m = tiny_loaded(n_layers=6, kv_shared=3)  # live layers 0-1; 2+ are dead
    with steer_layers(m, {1: VEC}, 1.0):
        pass
    assert capsys.readouterr().err == ""
    with steer_layers(m, {1: VEC, 2: VEC, 5: VEC}, 1.0):
        pass
    assert "WARNING: steering layers [2, 5]" in capsys.readouterr().err
    with steer(m, 4, VEC, 1.0):
        pass
    assert "[4]" in capsys.readouterr().err
    warn_dead_layers(m, [0])
    assert capsys.readouterr().err == ""


def test_steering_vector_scales_unit_direction():
    v = steering_vector(torch.tensor([3.0, 4.0]), 10.0)
    assert torch.allclose(v, torch.tensor([6.0, 8.0]))
    v64 = steering_vector(torch.tensor([0.0, 2.0], dtype=torch.float64), 5.0)
    assert v64.dtype == torch.float32 and torch.allclose(v64, torch.tensor([0.0, 5.0]))


def test_run_on_cpu_moves_inputs_and_outputs():
    seen = []
    lin = torch.nn.Linear(2, 2)
    _run_on_cpu(lin, torch.device("meta"))
    lin.register_forward_pre_hook(lambda _m, args: seen.append(args[0].device))
    out = lin(torch.ones(1, 2))
    assert seen == [torch.device("cpu")]
    assert out.device == torch.device("meta")
