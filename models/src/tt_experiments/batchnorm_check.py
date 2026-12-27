"""A single two-layer BatchNorm regression, including the native saved statistics."""

import torch
from torch import nn
from torch.nn import functional as F


class BatchNormCheck(nn.Module):
    def __init__(self):
        super().__init__()
        # Equal-width layers deliberately share the same initial statistics.
        # The second epsilon gives an exact nonzero input gradient in BF16.
        self.first = nn.BatchNorm2d(32, momentum=1.0)
        self.second = nn.BatchNorm2d(32, momentum=0.25, eps=12.0)

    @staticmethod
    def fixture():
        def pair(a, b):
            return torch.tensor([a, b], dtype=torch.float32).view(2, 1, 1, 1).repeat(1, 32, 1, 1)

        return {"x": pair(1, 3), "dy": pair(0.25, 1)}

    @staticmethod
    def layer(bn, x, name, observations):
        # AOTAutograd functionalizes this op just as it does nn.BatchNorm2d.
        # Returning the actual saved tensors makes a forward-only false pass visible.
        y, mean, invstd = torch.ops.aten._native_batch_norm_legit.default(
            x, bn.weight, bn.bias, bn.running_mean, bn.running_var, True, bn.momentum, bn.eps
        )
        with torch.no_grad():
            evaluation = F.batch_norm(
                x, bn.running_mean, bn.running_var, bn.weight, bn.bias, training=False, eps=bn.eps
            )
        observations.update(
            {
                f"{name}.normalized": y.detach(),
                f"{name}.mean": mean.detach(),
                f"{name}.invstd": invstd.detach(),
                f"{name}.running_mean": bn.running_mean,
                f"{name}.running_var": bn.running_var,
                f"{name}.eval": evaluation,
            }
        )
        return y

    def forward(self, x):
        observations = {}
        first = self.layer(self.first, x, "first", observations)
        second = self.layer(self.second, x * 2, "second", observations)
        return first + second, observations

    def statistics(self, observations):
        """Derive the variance seen by backward on the host, outside measured work."""
        stats = {f"bn:{name}": t.detach().cpu().clone() for name, t in observations.items()}
        for name, bn in (("first", self.first), ("second", self.second)):
            invstd = stats[f"bn:{name}.invstd"].double()
            stats[f"bn:{name}.implied_variance"] = invstd.reciprocal().square() - bn.eps
        return stats
