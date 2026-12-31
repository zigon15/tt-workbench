# Crank pool flatten

Untested TT-Crank performance candidate for the aligned TT-MLIR builder.

**Problem.** Flattening a pooled NHWC result through NCHW can materialise short, unaligned rows immediately before the classifier.

**Solution.** [Builder rewrite](tt-mlir/01-pool-flatten.patch) recognises value-only BF16 max pooling, the NHWC-to-NCHW permutation and a static batch-preserving flatten. Collapse H and W before transposing. For example, `[1,6,6,256] → [1,36,256] → [1,256,36] → [1,9216]` preserves the original channel-major feature order. Indexed pooling, tile-aligned widths and non-tile-aligned channel counts keep the existing path.

**Performance.** Two reshape dispatches together cost 227,509 of 476,414 cycles in standard compiled Crank L1 BF16 AlexNet inference, seed 7, `7558d7e0:alexnet`. The contribution of the final reshape alone is unknown. Risk is moderate: padding or extra transposes could outweigh savings.

**Validation.** Untested. Check final IR for elimination of the original permutation, including graphs that also consume the unflattened result. Confirm feature order and gradients on rectangular inputs and multiple batches.
