# p2-bn-fold · Superseded

The [TT-XLA rewrite](tt-xla/01-fold-eval-batch-norm.patch) folded single-use
inference BatchNorm into convolution weights and bias to eliminate a separate
normalisation. [CPU tests](../../../../tests/test_resnet_performance.py) cover
shared outputs and training exclusions.

**Performance:** [Native folding matched this rewrite](../../../../docs/optimisations.md#standard-build-confirmation)
on ResNet-18 64×64 and 224×224 inference. No additional saving was established.

**Replacement:** Use `--conv-multiply-fusion`. Revisit if a supported inference
pattern misses native folding and a matched comparison demonstrates a benefit.
