# Original height reduction patch

## Problem

Height reduction could write results to the wrong core.

## Solution

The [original patch](tt-metal/07-reduction-shards.patch) routes reduced tiles to the output owner.

## Performance

Cross-grid traffic depends on output placement. See [measured costs](../../../fixes/reduction-shards/README.md#performance).

## Validation

See [operator checks](../../../fixes/reduction-shards/README.md#operator-validation).

## Retirement decision

The shared implementation adds L1 and height-slice restrictions. Keep the earlier bytes for saved regression comparisons.
