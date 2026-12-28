# Channels-last inference

[TT-XLA](tt-xla/01-channels-last.patch) flattens channels-last rows for
inference normalisation, ReLU and residual additions so inverse permutations
can cancel. Host input packing is a [separate option](../../../docs/optimisations.md#workbench-overrides).

**Performance:** Unmeasured on device. [CPU regressions](../../../tests/test_resnet_performance.py)
check eager equivalence with and without bias and reuse of updated statistics.
