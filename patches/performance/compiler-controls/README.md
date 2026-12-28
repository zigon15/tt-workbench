# Compiler controls

[TT-XLA](tt-xla/01-forward-optimizer-controls.patch) exposes native TT-MLIR
options including binary activation fusion. [TT-MLIR](tt-mlir/01-convolution-tuning.patch)
applies convolution settings consistently during layout validation, weight
preparation and execution. Check [actual dispatches](../../../docs/optimisations.md#workbench-overrides):
sharding can leave requested settings inactive.

**Performance:** [ResNet-18 64×64 inference](../../../docs/optimisations.md#workbench-optimisations)
against level 2 native folding saved 34.2% of device cycles with double
buffering, 2.9% with binary activation fusion and 36.8% with both.
Buffers require more L1. At 224×224 activation reuse stayed off and the
trial used 19.6% more cycles.
The [combined Full run](../../../docs/optimisations.md#full-tt-xla-inference-baseline)
verified both buffers on ResNet-18 and AlexNet with binary fusion off.

**Validation:** [Host tests](../../../tests/test_compiler_search.py) cover
option routing. Binary activation fusion [failed a Transformer gradient check](../../../docs/optimisations.md#fusion-experiments).
