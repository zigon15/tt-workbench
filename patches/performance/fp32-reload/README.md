# Full-precision convolution reload

**Historical · unavailable on the shared TT-Metal pin.** Preserve the last intermediate sum when Blackhole convolution uses the L1 accumulator.

## Problem

The packer can combine intermediate blocks in local memory. A bias-free convolution still reloads the partial for the final block. Skipping reload configuration whenever packing is enabled leaves this read unprotected.

## Solution

[TT-Metal](tt-metal/01-reload.patch) reloads the last bias-free partial at full precision for eligible multi-block Blackhole convolutions, including L1 accumulation. This extends the [standard partial-sum fix](../../archive/fixes/conv-fp32/README.md).

The sharded and width-sharded factories configure unpacking for FP32 destinations when there are multiple reduction blocks, no bias and tiled output. The sharded path retains the 1D depthwise exclusion.

## Performance

**Unmeasured in isolation · low risk.** This changes the format used by an existing reload. Unpacking throughput may change. The patch adds no separate convolution or new partial buffer.

## Validation

The [six-set Full run](../../../docs/optimisations.md#full-tt-xla-inference-baseline) passed inference checks. Bias-free convolutions were present, but the trace did not confirm an eligible final reload. Isolated accuracy and training effects remain unknown.
