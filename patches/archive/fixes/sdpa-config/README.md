# Original attention precision patch

## Problem

Fused attention could drop explicit math settings.

## Solution

The [original patch](tt-mlir/04-sdpa-config.patch) carries compute configuration through fusion and lowering.

## Performance

See [attention measurements](../../../fixes/sdpa-config/README.md#performance).

## Validation

See [precision and dispatch checks](../../../fixes/sdpa-config/README.md#validation).

## Retirement decision

The shared port preserves these edits without requiring the historical convolution arithmetic changes.
