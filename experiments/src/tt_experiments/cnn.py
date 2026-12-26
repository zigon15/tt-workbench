"""Small convolution fixtures shared by the CPU and TT workers."""

from torch import nn


class SingleConv(nn.Module):
    input_channels = 32
    sizes = (8, 16, 32)
    backward_paths = ("native", "matmul", "none")
    training_batch_size = 1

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
