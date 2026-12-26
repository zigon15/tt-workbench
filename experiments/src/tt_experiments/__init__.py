"""Fixed-shape training and inference experiments."""

from .cnn import SingleConv, TinyCNN
from .resnet18 import ResNet18
from .simple import AlexNet, EncoderDecoderCNN, ResidualCNN, TinyMLP

BENCHMARKS = {
    "tiny_cnn": TinyCNN,
    "tiny_mlp": TinyMLP,
    "alexnet": AlexNet,
    "resnet18": ResNet18,
    "residual_cnn": ResidualCNN,
    "encoder_decoder_cnn": EncoderDecoderCNN,
}
MODELS = {**BENCHMARKS, "single_conv": SingleConv}


def make_model(name, size):
    cls = MODELS[name]
    return cls(size) if getattr(cls, "vector", False) else cls()
