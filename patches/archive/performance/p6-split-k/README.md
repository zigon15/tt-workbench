# p6-split-k · Regression

## Problem

An output with one spatial position offers little spatial parallelism. With many input channels, a few cores may perform most of the dot product.

## Solution

The [TT-XLA rewrite](tt-xla/01-split-small-convolutions.patch) split wide channel reductions on 1×1 feature maps into four batched products and a final sum to expose more parallel work. Each product consumes a different quarter of the input channels and corresponding weights.

## Validation

[CPU tests](../../../../tests/test_resnet_performance.py) cover the rewrite and its shape guards.

## Performance

[ResNet-18 32×32 inference](../../../../docs/optimisations.md#workbench-optimisations) passed numerical checks but used **1.4% more cycles** than the control.

## Retirement decision

Keep the native convolution. Revisit if a kernel can reduce partial sums more cheaply or a trace shows enough unused parallelism to offset the extra reduction.
