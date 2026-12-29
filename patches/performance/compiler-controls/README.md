# Compiler controls

**Opt-in · reference TT-XLA and TT-MLIR.** Make native compiler options
available for experiments with shared settings across models.

## Problem

Several compiler options have no path through the frontend. Changing
only runtime settings can also invalidate a layout: two activation
buffers need more L1 than the compiler budgeted for one.

## Solution

[TT-XLA](tt-xla/01-forward-optimizer-controls.patch) exposes native TT-MLIR
options including binary activation fusion. [TT-MLIR](tt-mlir/01-convolution-tuning.patch)
applies convolution settings consistently during layout validation, weight
preparation and execution. Check [actual dispatches](../../../docs/optimisations.md#workbench-overrides):
sharding can leave requested settings inactive.

- **Double buffering** lets a reader prepare the next block while the
  kernel consumes the current one. Both blocks occupy local memory.
- **Binary activation fusion** can apply an activation inside the preceding
  binary operation, saving a dispatch and an intermediate read/write.

## Performance

[ResNet-18 64×64 inference](../../../docs/optimisations.md#workbench-optimisations),
level 2, BF16, HiFi4/FP32. Baseline: native folding, 378,086 median cycles.

| Enabled options | Device cycles saved |
|---|---:|
| Double buffering | 34.2% |
| Binary activation fusion | 2.9% |
| Both (238,774.5 cycles) | 36.8% |

In a separate 224×224 activation reuse trial, block sharding left reuse off and the
trial used 19.6% more cycles.
The [combined Full run](../../../docs/optimisations.md#full-tt-xla-inference-baseline)
verified both buffers on ResNet-18 and AlexNet with binary fusion off.

## Validation

[Host tests](../../../tests/test_compiler_search.py) cover
option routing. Binary activation fusion [failed a Transformer gradient check](../../../docs/optimisations.md#fusion-experiments).
