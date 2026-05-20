import torch
from src.server.fedavg import fedavg

def test_fedavg_returns_average():
    a = {"w": torch.tensor([1.0, 3.0])}
    b = {"w": torch.tensor([3.0, 5.0])}
    out = fedavg([a, b])
    assert torch.allclose(out["w"], torch.tensor([2.0, 4.0]))
