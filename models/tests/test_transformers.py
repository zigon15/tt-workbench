import pytest
import torch

from tt_experiments import MODELS, benchmark_names
from tt_experiments.transformers import EncoderBlock


@pytest.mark.parametrize(
    "name,size,shape,output",
    [("simple_transformer", width, (1, 32, width), (1, 32, width)) for width in (64, 32, 128)]
    + [("vit", 32, (1, 3, 32, 32), (1, 10))],
)
def test_transformer_training(name, size, shape, output):
    spec = MODELS[name]
    assert name in benchmark_names()
    assert spec.input_shape(size, True) == spec.input_shape(size, False) == shape
    model = spec.create(size).bfloat16()
    blocks = [module for module in model.modules() if isinstance(module, EncoderBlock)]
    assert len(blocks) == (2 if name == "vit" else 1)
    assert all(block.key.bias is None for block in blocks)
    x = torch.randn(shape, dtype=torch.bfloat16, requires_grad=True)
    y = model(x)
    assert y.shape == output
    y.backward(torch.randn_like(y))
    for operand in (x, *model.parameters()):
        assert operand.grad is not None and torch.isfinite(operand.grad).all()
    with torch.no_grad():
        assert torch.equal(model.eval()(x), y)
