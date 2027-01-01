# Direct unpadded readback

**Candidate · aligned TT-XLA · TT-MLIR · [combined verification](../../../docs/optimisations.md#native-kernel-candidates).**

## Problem

The [standard rewrite](../../fixes/sharded-readback/README.md) copies unaligned L1 shards to tiled DRAM before converting to row-major layout.

## Solution

The [replacement](tt-mlir/01-aligned-native-readback.patch) lets `to_layout` request interleaved DRAM directly from TT-NN's `untilize_with_unpadding`. The verifier and decomposition share a predicate for static rank 2–4 BF16 tensors with full padded shard widths. Padded matrix heights require whole matrices per shard. Other unaligned readbacks retain the tiled copy.

## Performance

The [combined check](../../../docs/optimisations.md#native-kernel-candidates) reduced Tiny CNN training from 59 calls to 58. Tracked peak live memory stayed at 10,617,372 bytes. Device cycles, DRAM traffic and per-core L1 pressure remain unmeasured.

## Validation and limitations

`sharded_readback.mlir` passed FileCheck for widths 8, 16 and 47 and unchanged controls. The eligible rewrites omit the tiled copy.

**Tiny CNN 8×8, level 2 native backward (`14de9d61` → `03019505`).** The standard runtime IR copied the tiled `32×1×8×8` BF16 result to DRAM at `%32` before `to_layout` at `%33`. Dispatches `1000448` and `1001472` confirmed the copy and unpadding. The combined build emitted one `to_layout` at `%32`. Dispatch `1000448` ran `UntilizeWithUnpaddingDeviceOperation` directly from height-sharded L1 to interleaved DRAM. The padded batch completed.

All four tensors matched the standard build exactly. **Pre-existing mismatch:** `conv1.weight.grad` and `x.grad` retained 23 and three elementwise failures against CPU BF16 respectively. Parameter cosine was 0.999480 and norm ratio 0.998818. No failures were new or worse. Widths 16 and 47 still lack device checks, and this case does not resolve the separate [concat restriction](https://github.com/tenstorrent/tt-metal/issues/41504).
