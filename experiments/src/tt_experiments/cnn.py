"""Roadmap tests 0 and 1. Keep model code independent of the execution backend."""

from torch import nn


class SingleConv(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(32, 32, 1, bias=False)

    def forward(self, x):
        return self.conv1(x)


class TinyCNN(SingleConv):
    def __init__(self):
        super().__init__()
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(32, 32, 1, bias=False)

    def forward(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        return self.conv2(x)


MODELS = {"single_conv": SingleConv, "tiny_cnn": TinyCNN}
