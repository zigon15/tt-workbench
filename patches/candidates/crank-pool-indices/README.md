# Indexed max-pooling for Crank autograd

**Candidate · TT-Crank / TT-MLIR · aligned level 0.** Retain pooling indices for backward.

## Problem

The compiled max-pool lowering returns a value and `None`. AlexNet
training reads the second result for backward, stopping compilation.

## Solution

[Emit indexed pooling](tt-mlir/01-indexed-pool.patch) when the second
result is live. Return per-channel spatial offsets and sum gradients at
the winners, including overlapping windows. Select [spatial indexing](../crank-spatial-index/README.md)
first for the scatter builder. Value-only pooling keeps its original path.

## Validation

`test_indexed_pool.py` compares values, indices, ties and overlapping
gradients against CPU. See the [compiled controls](../../../docs/model-correctness.md#tt-crank-results).
The direct test passed and the [isolated ResNet-18 layer](../../../docs/crank.md#compiled-operator-checks)
returned exact values with input-gradient cosine 0.999999.

## Performance

**Untimed · moderate risk.** Materialising indices increases memory use.
Backward adds layout conversions and scatter.

## Limitations

Indexed path requires NCHW, floor mode and unit dilation. Eager
placeholder indices are outside this candidate.
