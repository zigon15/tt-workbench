# TT-XLA standard fixes

Reference and aligned pin `9570c9b7`. [Regression and removal rules](../README.md#reproducing-and-retiring-fixes).

- [01 · BatchNorm running variance with the pinned wheel](01-batch-norm-wheel/README.md) (both stacks)
- [02 · Initialise the StableHLO flag before PJRT loads Tracy](02-tracy-env-init/README.md) (reference only)
