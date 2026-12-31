# Extended convolution and layout controls

**Opt-in · reference TT-MLIR and TT-Metal.** Select [compiler-controls](../compiler-controls/README.md) first.

## Problem

A grid with more active cores can reduce work per core but require a costly redistribution of the input. A global convolution setting can also fit one grid and leave another with fractional channel blocks.

## Solution

At level 2 the [TT-MLIR convolution controls](tt-mlir/01-conv-parameters.patch) expose block sizes, buffering, reader splitting and halo placement. [Layout search](tt-mlir/02-layout-search.patch) adds a beam width and `auto-grid` ranking by estimated tile work and reshard cost. The beam width limits how many choices survive each search step.

For static ungrouped convolutions, `auto-grid` estimates work on each eligible sharded L1 layout:

```text
work = ceil(output tiles / cores) × ceil(reduction length / 32)
score = 64 × work
if redistribution is needed: add 1100 + floor(input bytes / (32 × cores))
```

Lower scores rank first. These weights approximate compute, launch and transfer costs. Ties preserve compiler order. For width sharding, [TT-Metal](tt-metal/01-guard-width-divisor.patch) falls back to divisor one when the experimental divisor cannot evenly split padded channels.

## Performance

**Isolated cost unmeasured · moderate risk.** A wider search adds compiler work. A poor estimate can introduce reshards, and extra buffering consumes L1. The [combined Full run](../../../docs/optimisations.md#full-tt-xla-inference-baseline) requested `auto-grid` alongside the other five performance sets. The recorded cycle changes belong to the combination.

## Validation

[Host tests](../../../tests/test_compiler_search.py) cover routing. Automatic grid scoring requires [BF16 and explicit HiFi4](../../../docs/optimisations.md#workbench-overrides).
