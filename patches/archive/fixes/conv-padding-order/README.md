# Original convolution padding patch

## Problem

Constraint queries exchanged the bottom and left padding.

## Solution

The [original diff](tt-mlir/09-conv-padding-order.patch) passes TT-NN padding directly.

## Performance

See the [layer measurements](../../../fixes/conv-padding-order/README.md#performance).

## Validation

The [asymmetric padding checks](../../../fixes/conv-padding-order/README.md#validation) cover the original and updated implementations.

## Retirement decision

The current port preserves the edits against the shared compiler revision. Keep this version for historical hashes.
