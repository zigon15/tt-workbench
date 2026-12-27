"""Small dropout-free encoders with explicit attention operations for tracing."""

import torch
from torch import nn


class EncoderBlock(nn.Module):
    def __init__(self, width, heads=2):
        super().__init__()
        self.heads = heads
        self.scale = (width // heads) ** -0.5
        self.norm1 = nn.LayerNorm(width)
        self.query = nn.Linear(width, width)
        # A shared key bias shifts every score in a row by the same amount.
        # Softmax cancels it, leaving an identically zero gradient in exact arithmetic.
        self.key = nn.Linear(width, width, bias=False)
        self.value = nn.Linear(width, width)
        self.projection = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(
            nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width)
        )

    def forward(self, x):
        batch, tokens, width = x.shape
        normalized = self.norm1(x)

        def split_heads(layer):
            return layer(normalized).reshape(batch, tokens, self.heads, -1).transpose(1, 2)

        q, k, v = split_heads(self.query), split_heads(self.key), split_heads(self.value)
        attention = torch.softmax((q @ k.transpose(-2, -1)) * self.scale, dim=-1)
        context = (attention @ v).transpose(1, 2).reshape(batch, tokens, width)
        x = x + self.projection(context)
        return x + self.mlp(self.norm2(x))


class SimpleTransformer(nn.Module):
    """Encode continuous token features while preserving sequence length."""

    def __init__(self, width=64, tokens=32):
        super().__init__()
        self.position = nn.Parameter(torch.randn(1, tokens, width) * 0.02)
        self.block = EncoderBlock(width)
        self.norm = nn.LayerNorm(width)

    def forward(self, x):
        return self.norm(self.block(x + self.position))


class VisionTransformer(nn.Module):
    """A 32×32 RGB classifier with non-overlapping 4×4 patches and mean pooling."""

    def __init__(self):
        super().__init__()
        self.embedding = nn.Linear(3 * 4 * 4, 64)
        self.position = nn.Parameter(torch.randn(1, 64, 64) * 0.02)
        self.blocks = nn.Sequential(EncoderBlock(64), EncoderBlock(64))
        self.norm = nn.LayerNorm(64)
        self.classifier = nn.Linear(64, 10)

    def forward(self, x):
        batch = x.size(0)
        patches = x.reshape(batch, 3, 8, 4, 8, 4).permute(0, 2, 4, 1, 3, 5)
        tokens = self.embedding(patches.reshape(batch, 64, 48)) + self.position
        return self.classifier(self.norm(self.blocks(tokens)).mean(dim=1))
