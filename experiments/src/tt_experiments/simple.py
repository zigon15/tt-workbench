"""Small fixed-shape benchmarks with no downloads or stochastic layers."""

from torch import nn


class TinyMLP(nn.Module):
    sizes = (128, 32, 64)
    backward_paths = ("native", "none")
    training_batch_size = 1
    vector = True

    def __init__(self, features=128):
        super().__init__()
        self.fc1 = nn.Linear(features, features * 2)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(features * 2, features)

    def forward(self, x):
        return self.fc2(self.relu(self.fc1(x)))


class ResidualCNN(nn.Module):
    sizes = (16, 8, 32)
    input_channels = 32
    backward_paths = ("native", "none")
    training_batch_size = 1

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(32, 32, 3, padding=1, bias=False)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(32, 32, 3, padding=1, bias=False)

    def forward(self, x):
        return x + self.conv2(self.relu(self.conv1(x)))


class EncoderDecoderCNN(nn.Module):
    sizes = (32, 16, 64)
    input_channels = 3
    backward_paths = ("native", "none")
    training_batch_size = 1

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(32, 3, 3, padding=1)
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


class AlexNet(nn.Module):
    """224px AlexNet. Omit dropout so repeated passes have the same reference."""

    sizes = (224,)
    input_channels = 3
    backward_paths = ("native", "none")
    training_batch_size = 1

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 11, stride=4, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(3, 2),
            nn.Conv2d(64, 192, 5, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(3, 2),
            nn.Conv2d(192, 384, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(384, 256, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(3, 2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 6 * 6, 4096),
            nn.ReLU(),
            nn.Linear(4096, 4096),
            nn.ReLU(),
            nn.Linear(4096, 1000),
        )

    def forward(self, x):
        return self.classifier(self.features(x))
