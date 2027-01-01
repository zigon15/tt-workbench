# Original singleton mean patch

## Problem

Singleton spatial reductions rounded BF16 midpoints incorrectly.

## Solution

The [original diff](tt-metal/05-batch-mean.patch) rounds the FP32 batch mean before centring.

## Performance

The original cost was unmeasured. See the [current measurements](../../../fixes/batch-mean/README.md#performance).

## Validation

The [midpoint tests](../../../fixes/batch-mean/README.md#validation) cover both signs and mantissa parities.

## Retirement decision

The current diff preserves the edits with context compatible with the saved variance helper. Keep these bytes for archived CNN manifests.
