# Direct unpadded readback

**Candidate · aligned TT-XLA · TT-MLIR · [combined verification](../../../docs/optimisations.md#native-kernel-candidates).**

## Problem

The [standard rewrite](../../fixes/sharded-readback/README.md) copies unaligned L1 shards to tiled DRAM before converting to row-major layout.

## Solution

The [replacement](tt-mlir/01-aligned-native-readback.patch) lets `to_layout` request interleaved DRAM directly from TT-NN's `untilize_with_unpadding`. The verifier and decomposition share a predicate for static rank 2–4 BF16 tensors with full padded shard widths. Padded matrix heights require whole matrices per shard. Other unaligned readbacks retain the tiled copy.

## Performance

Unmeasured. The direct writer may save one dispatch and a tiled temporary. DRAM traffic and L1 pressure remain unverified.

## Validation and limitations

`sharded_readback.mlir` passed FileCheck for widths 8, 16 and 47 and unchanged controls. The eligible rewrites omit the tiled copy. Device readback and native gradients remain unverified. Padded batches need a hang check given the separate [concat restriction](https://github.com/tenstorrent/tt-metal/issues/41504).
