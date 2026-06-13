import torch
import pytest
from src.model import Model

def test_forward_output():
    mod = Model()
    dummy = torch.tensor([[0, 1, 2]])
    out = mod.forward(dummy)
    assert out is not None
    assert isinstance(out, torch.Tensor)
