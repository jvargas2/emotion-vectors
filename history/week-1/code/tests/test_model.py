from types import SimpleNamespace

from emotion_vectors.model import live_layers


def test_live_layers_stop_before_kv_shared():
    # Gemma-4-E4B: 42 layers, last 18 reuse earlier keys/values -> steering 23+ is dead
    assert live_layers(SimpleNamespace(num_hidden_layers=42, num_kv_shared_layers=18)) == list(range(23))
    assert live_layers(SimpleNamespace(num_hidden_layers=10, num_kv_shared_layers=0)) == list(range(10))
