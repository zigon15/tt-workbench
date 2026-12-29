# Truncate floating-point indices during constant evaluation

**Standard · aligned TT-MLIR · verified on TT-Crank level 0.** Preserve integer conversion
when compiling nearest-neighbour coordinates.

## Problem

`1cb83490:decoder_upsample` emitted `arange(16) * 0.5` and an integer
cast. TOSA casts round to nearest even, so index 3 read row 2 instead
of row 1. Index 15 could select row 8 outside an eight-row input.
The generated LLVM IR contains `llvm.intr.roundeven` before `fptosi`.
TTIR's own constant folder already requests `rmTowardZero`.

## Solution

[Remove the fractional part](tt-mlir/01-truncate.patch) with floor for
positive values and ceil otherwise before TOSA casts float to non-boolean
integers. Preserve existing saturation and boolean handling. The
[spatial indexing fix](../crank-spatial-index/README.md) consumes the indices.

## Validation

`typecast.mlir` passed FileCheck for conversion order. `test_cast_truncation.py`
passed positive and negative halves against CPU.
The [decoder check](../../../docs/crank.md#compiled-operator-checks)
returned exact values and gradients after explicit truncation.

## Performance

**Untimed · low risk.** Additional arithmetic in host constant evaluation.

## Limitations

Shared TTIR-to-Linalg code, tested here through Crank. Device-only casts
and non-finite or out-of-range input semantics are outside this check.

## Upstream status

The aligned pin rounds fractional values in the TOSA path. Remove once
upstream passes the signed cast, FileCheck and decoder gradient regressions.
