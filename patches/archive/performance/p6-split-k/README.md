# p6-split-k · Regression

The [TT-XLA rewrite](tt-xla/01-split-small-convolutions.patch) split wide
channel reductions on 1×1 feature maps into four batched products and a final
sum to expose more parallel work. [CPU tests](../../../../tests/test_resnet_performance.py)
cover the rewrite and its shape guards.

**Performance:** [ResNet-18 32×32 inference](../../../../docs/optimisations.md#workbench-optimisations)
passed numerical checks but used **1.4% more cycles** than the control.

**Replacement:** Keep the native convolution. Revisit if a kernel can reduce
partial sums more cheaply or a trace shows enough unused parallelism to
offset the extra reduction.
