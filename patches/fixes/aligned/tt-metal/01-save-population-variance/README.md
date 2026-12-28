# Aligned TT-Metal 01 · Saved population variance

TT-Metal `cffd1752` applies Bessel's correction when updating running
variance. StableHLO needs the population variance used in forward instead.
The [helper](01-save-population-variance.patch) saves that value before
rounding. Public `ttnn::batch_norm` keeps the sample variance update.
Requires the matching [TT-MLIR runtime](../../tt-mlir/04-save-population-variance/README.md).

**Verification and cost:** [Public API regressions](../../../../../docs/optimisations.md#aligned-batchnorm)
covered training, inference and aliasing. The [isolated layer](../../../../../docs/optimisations.md#aligned-cnn-layers)
used 1.08% fewer median cycles with the compiler changes. Independent cost
is unmeasured. Retire together when upstream exposes the required saved
statistics and passes the same tests.
