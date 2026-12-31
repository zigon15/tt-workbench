# Historical evidence

These references preserve [archive protection](../packages/tt-trace/src/tt_trace/retention.py) for controls and checks cited in earlier reports. Retrieve the original settings and measurements with `git show 3c75ff18b421:docs/optimisations.md` or `git show 3c75ff18b421:docs/stack-alignment.md`.

| Finding | Historical evidence |
|---|---|
| [Crank mock grid](setup.md#compatibility) | `ad18f875` aborted before dispatch on 12×10 versus 13×10. `980b0527` skipped execution because the launcher receipt was stale. |
| [Report memory](campaigns.md#report-recovery) | ResNet-18 `653fd93c` exceeded its 29.34 GiB reservation (31.32 GiB). Offline replay used 4.25 GiB. Incomplete timing and failed gradients still exclude it. |
| [Reference startup and convolution](operator-results.md#startup-and-convolution-candidate-checks) | XLA `f62bbc46`, MLIR `991ad129`: stride-2 convolution `1b556bde`, encoder-decoder `26964af9`. Sliced convolution confirmation used MLIR `b2311a2a`. |
| [Fusion](focus-results.md#sdpa-config-validation) | Screen `7554dbb9`. SDPA series `fe8b19cf`, MLIR tree `87da349b`. At HiFi4/FP32, `02cd870a` confirmed 42,215 cycles versus 63,111 unfused. |
| [Aligned standard checks](operator-results.md#aligned-standard-verification) | `82bf99a3` interrupted before tensors. Projection `d9376b57`, block and projection `db2538eb`, final BatchNorm `d00adc71`. |
| [Singleton mean](operator-results.md#aligned-singleton-batchnorm) | Second seed `9b7a682b`, two-layer control `d1a86550`. |
| [Residual guard](operator-results.md#isolated-residual-guard) | Standard `197fe174` and promoted inference `3165ee38`. |
| [Projection](operator-results.md#resnet-18-projection) | Standard `d3449027`, fusion `11129dc4`, CNN controls `056b4da0`. |
| [BF16 narrowing](operator-results.md#focused-correctness-checks) | Build `8f39d6bb`, series `4bfd7d09`, ResNet-18 `a9141318`, standard inference `5998fe03` and training `1ec43709`. |
| [Layout guards](operator-results.md#isolated-layout-guards) | AlexNet `446ed5ea` matched all 1,000 outputs. Tiny MLP controls: standard `13bdfdbe`, readback `1cfa444c`, grid `cad072c9`, reduction `beda22cd`. |
| [Shard attribution](operator-results.md#combined-shard-promotion-evidence) | `2ba53e83` → `50da01e5` changed arithmetic. The transition block recovered, but nine gradients elsewhere still failed. |
| [Aligned backend ports](stack-alignment.md#backend-ports) | Tracy `9c3ca7e5`. XLA training `e7e3e6f4`, fused attention `4ca1f832` and Crank integration `12604351` passed strict checks without fallbacks. |
