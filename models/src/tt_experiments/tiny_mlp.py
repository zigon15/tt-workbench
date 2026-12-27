from torch import nn


class TinyMLP(nn.Module):
    def __init__(self, features=128):
        super().__init__()
        self.fc1 = nn.Linear(features, features * 2)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(features * 2, features)

    def forward(self, x):
        return self.fc2(self.relu(self.fc1(x)))
