"""Exercise a Python value read between two trainable regions."""

from torch import nn


class DynamicMLP(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.project = nn.Linear(features, features)
        self.output = nn.Linear(features, features)

    def forward(self, x):
        hidden = self.project(x)
        if x.mean(dim=(0, 1)).item() > 0:
            hidden = hidden.relu()
        else:
            hidden = (-hidden).relu()
        return self.output(hidden)
