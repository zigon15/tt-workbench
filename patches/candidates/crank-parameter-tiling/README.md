# Crank parameter tiling

Untested TT-Crank performance candidate for aligned TT-MLIR and its TTNN runtime.

**Problem.** Inference can dispatch tiling and padding kernels when binding linear weights and biases. Crank already retains converted storage after binding.

**Solution.** [Host preparation](tt-mlir/01-parameter-tiling.patch) passes the slots of static parameters used only as linear weights or biases to the native runner. On a single device, eligible contiguous BF16 vectors and matrices are tiled on the host before the existing upload and binding path. For example, a linear bias with one logical row acquires tile padding before transfer. The requested layout must be tiled, unsharded DRAM. The existing storage version check and replacement mechanism own reuse; no global tensor cache is added. Device-resident inputs, training and type changes bypass it.

**Performance.** Standard compiled Crank L1 BF16 inference, seed 7, `7558d7e0`: all tiling operations together cost 27,667 cycles on Tiny MLP and 102,079 on AlexNet. These include activations and are not predicted savings. Large weight copies and padded bias uploads can increase host time, RAM and transfer volume. End-to-end risk is high.

**Validation.** Untested. Rebuild the runtime and binding together. Check borrowed storage lifetime, shared parameters, invalidation and repeated calls.
