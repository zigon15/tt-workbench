# Kernel improvements

After [model correctness](next_steps.md#current-priority-model-correctness), compare [opt-in replacements](../../patches/candidates/README.md#native-replacements) against standard guards under the [validation policy](../../AGENTS.md#validation-guards-and-native-kernel-fixes). The [combined XLA checks](../optimisations.md#native-kernel-candidates) cover matmul, halo and readback. Scatter has offline checks only.

## 1. Scatter across row boundaries

**Aligned TT-NN · [standard guard](../../patches/fixes/crank-scatter-row/README.md).** Both writers treat a logical row as one physical page. The [encoder-decoder check](../crank.md#level-2-scatter-and-compiler-queries) replaced an eight-core split with one full-row L1 shard. The following tilise and two memory conversions were already present. Tracked peak memory was unchanged; cycle cost is unknown.

Verify `noc_async_write_sharded` in both writers with partial-page offsets, full and split rows, then check exact Crank upsampling gradients.

## 2. Transposed sharded matmul

**Aligned backend · four reader guards standard.** The [MLP checks](../operator-results.md#transpose-layout-checks) each added one dispatch with unchanged tracked peak memory. The [operator checks](../operator-results.md#sharded-matmul-readers) reproduced all three additional defects with exact BF16 inputs. ViT replaced two reshards with two explicit transposes at unchanged dispatch count and tracked peak bytes. Cycles and NoC cost remain unknown.

| Reader | Exposure | Native implementation to investigate |
|---|---|---|
| [Multicast A](../../patches/fixes/matmul-transpose-shards/README.md) | Transformer MLP backward | Correct local tile order and sender selection across cores for 1D and 2D multicast. |
| [Reuse A](../../patches/fixes/matmul-reuse-transpose-a/README.md) | Both ViT attention backward blocks | Route tiles by transposed row and column across cores. Check local and split matrices separately. |
| [Reuse B](../../patches/fixes/matmul-reuse-transpose-b/README.md) | Operator only | Reorder tiles within each matrix on the owning core, preserving batch offsets. |
| [Multicast B](../../patches/fixes/matmul-mcast-transpose-b/README.md) | Operator only | Map output columns to source rows in L1 and across DRAM banks. Retain the stride-aware height-sharded path. |

The [combined training checks](../../patches/candidates/aligned-native-matmul/README.md#performance) covered both A readers, including a ViT attention cache hit. Backward matmul cycles increased on both models despite small reductions in whole-step span. Before replacing the guards, confirm cache rebinding with deliberately changed addresses and check whether the gap reductions repeat. Retain one-tile, untransposed, interleaved and explicit-transpose controls.

## 3. Convolution halo capacity

**All stacks · standard.** The [halo rewrite](../../patches/fixes/conv-halo-capacity/README.md#performance) splits images and concatenates results when a tile spans more than 65,535 input pages. Six padded slices consumed 751,173 cycles in `dc6cf370`; the fraction attributable to splitting is unknown. Aligned ResNet-18 training at 224×224 (`763f9c74`) exceeded the page limit before dispatch. The [aligned filter checks](../operator-results.md#aligned-input-filters) used three convolutions plus concat on ResNet-18 (80,396,248 tracked peak bytes). AlexNet rose from 49 to 77 calls with peak live bytes falling from 47,408,176 to 47,190,400. These are combined checks; cycle and NoC costs are unknown.

The [matched filter checks](../../patches/candidates/aligned-native-halo/README.md#performance) reproduced the same level 1 device costs with and without the segmented extension. AlexNet used ordinary height slicing, consistent with packing alone (`4237fe1d`). The [corrected mock grid](../../patches/candidates/aligned-native-halo/README.md#level-0-grid-validation) also allows level 0 AlexNet filter backward to keep the batch intact. Retain the split fallback for ResNet-18 when considering the aligned XLA replacement. Require a separate device reproducer for [per-image gathers](../../patches/candidates/aligned-segmented-halo/README.md#validation-and-limitations), including boundary-crossing tiles, shared output offsets, single images and oversized inputs.

## 4. Unaligned sharded readback

**All stacks · standard.** The [readback fix](../../patches/fixes/sharded-readback/README.md) copies tiled L1 shards to interleaved DRAM before row-major conversion. The [Residual CNN copy](../operator-results.md#shard-fix-device-costs) took 274 median cycles. The [aligned controls](../model-correctness.md#aligned-tt-xla-execution-failures) failed before returning gradients. The [combined build](../operator-results.md#aligned-layout-recovery) inserted one DRAM copy in Tiny CNN and Residual CNN and two in encoder-decoder. Aligned cycle and traffic costs are unknown.

The [direct writer](../../patches/candidates/aligned-native-readback/README.md#performance) removed one Tiny CNN dispatch with identical gradients and unchanged tracked peak memory, but increased summed dispatch cycles. Keep the standard copy. Revisit the writer if other widths justify it, checking widths 16 and 47 and aligned controls on device.

## 5. Remaining copies and conversions

Rank these by measured device cost. Skip permutations that compile away and copies absent from the target workload.

### Scatter update ordering

**All stacks · check whether the permutation materialises.** The [StableHLO lowering](../../patches/fixes/scatter/README.md) reorders updates before flattening. Crank enters at TTIR and skips this pass. The permutation's standalone cost is unknown.

If it incurs a copy, investigate reading updates in their original layout using the scatter dimension mapping. Test leading, interleaved and trailing window dimensions and exact decoder upsampling gradients.

### BatchNorm buffer copies

**All stacks · measure shared buffers first.** The [buffer isolation fix](../../patches/fixes/batch-norm/README.md) inserts `ttnn.assign` for shared writable statistics. Independent cost is unknown.

Investigate separate saved-statistics outputs that avoid copying shared inputs. Verify two layers sharing buffers, single-use controls, running updates, saved population variance and backward gradients.

### BF16 rounding fusion

**All stacks · defer until a workload shows material cost.** The [rounding guard](../../patches/fixes/bf16-roundtrip/README.md#performance) retains explicit narrowing. Diagnostic calls rose from 9 to 11 in inference and 18 to 22 in training. Measured ResNet-18 cycles were unchanged. [Crank BatchNorm](../crank.md#batchnorm-saved-statistics) added five to seven calls and 1,024–8,192 tracked peak bytes. Cycle cost is unknown.

Investigate folding the rounding operation into an adjacent kernel while preserving its exact position and ties-to-even semantics. Check the `257 → 256` boundary, the lossless reverse cast and exact gradients.
