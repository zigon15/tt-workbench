"""Check the ResNet-18 fixture independently of the profiler and viewer."""

import pytest
import torch

from tt_experiments import MODELS
from tt_experiments.resnet18 import BasicBlock, ResNet18


def test_resnet18_architecture():
    model = MODELS["resnet18"]()
    assert isinstance(model, ResNet18)
    assert model.backward_paths == ("native", "none")
    assert model.input_channels == 3
    assert model.sizes == (32, 64, 224)
    assert sum(p.numel() for p in model.parameters()) == 11_689_512
    for i, channels in enumerate((64, 128, 256, 512), start=1):
        stage = getattr(model, f"layer{i}")
        assert len(stage) == 2
        assert all(isinstance(block, BasicBlock) for block in stage)
        assert stage[0].conv1.out_channels == channels
        assert (stage[0].downsample is not None) == (i > 1)
        assert stage[1].downsample is None


@pytest.mark.parametrize("size", ResNet18.sizes)
@torch.no_grad()
def test_resnet18_inference(size):
    model = ResNet18().eval()
    x = torch.randn(1, model.input_channels, size, size)
    logits = model(x)
    assert logits.shape == (1, 1000)
    assert torch.isfinite(logits).all()
    # Compare the traceable pooling and classifier with standard PyTorch layers.
    model.avgpool = torch.nn.AdaptiveAvgPool2d(1)
    classifier = torch.nn.Linear(512, 1000)
    classifier.load_state_dict(model.fc.state_dict())
    model.fc = classifier
    torch.testing.assert_close(logits, model(x))
