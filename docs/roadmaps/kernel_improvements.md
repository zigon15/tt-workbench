# Kernel improvements

The review of [standard fixes](../../patches/fixes/README.md) identified
six opportunities. Priorities reflect correctness exposure and potential
cost. Follow the [guard policy](../../AGENTS.md#validation-guards-and-native-kernel-fixes)
and keep [model correctness](next_steps.md#current-priority-model-correctness)
first. Compare any approved replacement with the working path using strict
CPU checks, native gradients, device cycles, dispatches and peak memory.

## High priority

### Transposed sharded matmul

**Aligned backend · four reader guards standard.**
The [guard](../../patches/fixes/matmul-transpose-shards/README.md) rejects
multi-tile sharded left operands with `transpose_a` in 1D and 2D multicast.
The [MLP checks](../optimisations.md#transpose-layout-checks) each added
one dispatch with unchanged tracked peak memory. Cycle cost is unknown.

The [operator checks](../optimisations.md#sharded-matmul-readers) reproduced
all three additional defects with exact BF16 inputs. ViT replaced two
reshards with two explicit transposes at unchanged dispatch count and
tracked peak bytes. Cycles and NoC cost remain unknown. Use each working
guard and its interleaved or explicit-transpose control as the baseline.

| Reader | Exposure | Native implementation to investigate |
|---|---|---|
| [Reuse A](../../patches/fixes/matmul-reuse-transpose-a/README.md) | Both ViT attention backward blocks | Route tiles by transposed row and column across cores. Check local and split matrices separately. |
| [Reuse B](../../patches/fixes/matmul-reuse-transpose-b/README.md) | Operator only | Reorder tiles within each matrix on the owning core, preserving batch offsets. |
| [Multicast B](../../patches/fixes/matmul-mcast-transpose-b/README.md) | Operator only | Map output columns to source rows in L1 and across DRAM banks. Retain the stride-aware height-sharded path. |

Prioritise observed model paths. Measure NoC traffic against the compiler's
alternative layout and retain one-tile, untransposed and interleaved controls.

### Convolution halo capacity

**All stacks · standard.** The
[halo rewrite](../../patches/fixes/conv-halo-capacity/README.md#performance)
splits images and concatenates results when a tile spans more than 65,535
input pages. Six padded slices consumed 751,173 cycles in `dc6cf370`;
the fraction attributable to splitting is unknown. Aligned ResNet-18
training at 224×224 (`763f9c74`) exceeded the page limit before dispatch.
The [aligned filter checks](../optimisations.md#aligned-input-filters) used
three convolutions plus concat on ResNet-18 (80,396,248 tracked peak bytes).
AlexNet rose from 49 to 77 calls with peak live bytes falling from 47,408,176
to 47,190,400. These are combined checks; cycle and NoC costs are unknown.

Investigate gathering separate spans per image while keeping each within
the hardware limit. First check whether native DRAM slicing already fits:
packing alone (`4237fe1d`) matched all AlexNet filter tensors in 49 calls.
Check boundary-crossing tiles, single images and oversized inputs.

## Medium priority

### Scatter across row boundaries

**Aligned TT-NN · [candidate guard](../../patches/candidates/crank-scatter-row/README.md).**
The [encoder-decoder check](../crank.md#level-2-scatter-and-compiler-queries)
uses one full-row L1 shard. The following tilise and two memory conversions
were already present. Tracked peak memory was unchanged; cycle cost is
unknown. If approved separately, evaluate the `noc_async_write_sharded`
helper already used by gather and slice for both scatter writers.
Test partial-page offsets, full rows and split rows against the guard.

### Unaligned sharded readback

**All stacks · standard.** The
[readback fix](../../patches/fixes/sharded-readback/README.md) copies tiled
L1 shards to interleaved DRAM before row-major conversion. The
[Residual CNN copy](../optimisations.md#shard-fix-device-costs) took 274
median cycles. The [aligned controls](../model-correctness.md#aligned-tt-xla-execution-failures)
failed before returning gradients. The [combined build](../optimisations.md#aligned-layout-recovery)
inserted one DRAM copy in Tiny CNN and Residual CNN and two in encoder-decoder.
Aligned cycle and traffic costs are unknown.

Check whether TT-MLIR can use TT-NN's `untilize_with_unpadding` directly
from height-sharded input to interleaved output. Verify widths 8, 16 and
47, aligned controls and exact gradient readback. Confirm the copy disappears.

### Scatter update ordering

**All stacks · check whether the permutation materialises.** The
[StableHLO lowering](../../patches/fixes/scatter/README.md) reorders
updates before flattening. Crank enters at TTIR and skips this pass.
The permutation's standalone cost is unknown.

If it incurs a copy, investigate reading updates in their original layout
using the scatter dimension mapping. Test leading, interleaved and trailing
window dimensions and exact decoder upsampling gradients.

### BatchNorm buffer copies

**All stacks · measure shared buffers first.** The
[buffer isolation fix](../../patches/fixes/batch-norm/README.md) inserts
`ttnn.assign` for shared writable statistics. Independent cost is unknown.

Investigate separate saved-statistics outputs that avoid copying shared
inputs. Verify two layers sharing buffers, single-use controls, running
updates, saved population variance and backward gradients.

## Low priority

### BF16 rounding fusion

**All stacks · defer until a workload shows material cost.** The
[rounding guard](../../patches/fixes/bf16-roundtrip/README.md#performance)
retains explicit narrowing. Diagnostic calls rose from 9 to 11 in inference
and 18 to 22 in training. Measured ResNet-18 cycles were unchanged.
[Crank BatchNorm](../crank.md#batchnorm-saved-statistics) added five to
seven calls and 1,024–8,192 tracked peak bytes. Cycle cost is unknown.

Investigate folding the rounding operation into an adjacent kernel while
preserving its exact position and ties-to-even semantics. Check the
`257 → 256` boundary, the lossless reverse cast and exact gradients.
