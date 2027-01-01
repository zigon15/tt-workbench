# Source-built PyTorch/XLA variance correction

## Problem

Training updates require sample variance in the running buffer.

## Solution

The [source patch](pytorch-xla/01-batch-norm-running-var.patch) rescales the new variance before blending.

## Performance

Unmeasured; one correction per channel.

## Validation

See the [source and wheel checks](../../../fixes/batch-norm-running-var/README.md#validation).

## Retirement decision

The shared installation uses the wheel adapter. Applying both corrections would rescale the same update twice.
