# Split-row scatter

**Candidate · TT-XLA and TT-Crank · aligned TT-Metal · [offline checks only](../README.md#native-replacements).**

## Problem

The [standard guard](../../fixes/crank-scatter-row/README.md) rejects split rows because both writers address a whole row as one page.

## Solution

Apply [the inverse of the standard guard](tt-metal/00-restore-base.patch) first in the private build.

The [replacement](tt-metal/01-crank-native-scatter.patch) uses `noc_async_write_sharded` in the shared writer. Each chunk can cross pages before the barrier releases the source buffer. Split rows must consist of whole 32-byte-aligned L1 pages. Input restrictions remain in force.

## Performance

Unmeasured. Distributed writes can reduce contention but issue more NoC requests. The original eight-core layout used 128-byte pages per 1,024-byte row.

## Validation

[Direct checks](tt-metal/tests/test_native_scatter.py) are unrun. They require exact values for both writers on split and whole rows. The isolated upsampler gradient and the encoder-decoder layout still need confirmation.
