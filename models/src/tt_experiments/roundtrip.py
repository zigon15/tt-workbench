"""Expose a lost BF16 rounding boundary in both the output and a parameter gradient."""

import torch
from torch import nn


class BF16Roundtrip(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.gain = nn.Parameter(torch.ones(1, features))

    def forward(self, x):
        # Above 1, adjacent BF16 values differ by 2/256; below 1, by 1/256.
        # The powers of two make the scale changes exact. Folding the cast
        # pair would leave an identity instead of the rounded residual.
        shifted = 1.0 + x.float() / 256.0
        rounded = shifted.bfloat16().float()
        residual = ((rounded - 1.0) * 256.0).to(x.dtype)
        return residual * self.gain
