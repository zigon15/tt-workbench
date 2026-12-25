"""Fixed-shape training and inference experiments."""

from .cnn import SingleConv, TinyCNN
from .resnet18 import ResNet18

MODELS = {"tiny_cnn": TinyCNN, "single_conv": SingleConv, "resnet18": ResNet18}
