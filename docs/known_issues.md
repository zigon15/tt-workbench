# Known issues

Check this register before listing outstanding issues or starting an investigation. **Accepted** means the recorded discrepancy is tolerable for the stated use. **Deferred** means investigation is on hold. Both stay out of [active work](../notes.md) and routine issue summaries.

Match the stack, model, input, mode and symptom against the linked evidence. Reopen on a regression against a matched control, a trigger below, or an explicit request to revisit the issue. Record the trigger and evidence in `notes.md` and update this register. New failures, missing gradients and fallbacks are outside these exclusions.

Keep [strict CPU checks and ranking rules](../AGENTS.md#numerical-validation) unchanged. These decisions cover the recorded BF16 training checks. Single backward passes do not establish convergence.

## Accepted

| Scope | Evidence and reason | Reopen when |
|---|---|---|
| Aligned TT-XLA · Tiny CNN 8×8, Residual CNN 16×16 and encoder-decoder 32×32 · levels 0–2 | [Small CNN gradients](model-correctness.md#small-cnn-gradients) retain direction and magnitude. Recovered level 2 tensors match level 1 exactly. | Individual or aggregate gradient direction, magnitude or training stability deteriorates. |
| Compiled TT-Crank · same three small CNNs · level 0 | [All 16 outputs and gradients](crank.md#native-training-integration) match the accepted aligned XLA level 0 tensors exactly. | Individual or aggregate gradient direction, magnitude or training stability deteriorates. |
| Compiled TT-Crank · Residual CNN 16×16 and corrected encoder-decoder 32×32 · level 2 | [Tune](model-correctness.md#direct-frontend-comparison) matched all four Residual CNN tensors. [Scatter verification](crank.md#level-2-scatter-and-compiler-queries) matched all eight aligned XLA encoder-decoder tensors exactly. This excludes the broken `f85c4f53` encoder gradients. | Individual or aggregate gradient direction, magnitude or training stability deteriorates. |
| Aligned TT-XLA · isolated singleton BatchNorm · level 0 | [Two seeds](operator-results.md#aligned-singleton-batchnorm) retain six input-gradient errors each, with cosine ≥0.99998 and norm ratios near one. | A spatial control fails, or the discrepancy affects gradient quality or training stability. |
| Aligned TT-XLA · isolated AlexNet and ResNet-18 input filters · 224×224, levels 0–1 | [Independent row-major controls](model-correctness.md#input-convolution-checks) reproduce the corrected gradients exactly. [Native halo with the corrected mock grid](../patches/candidates/aligned-native-halo/README.md#level-0-grid-validation) also matched the standard AlexNet level 0 tensors. | The paths diverge, an exact one-hot check fails or gradient quality deteriorates. |

## Deferred

| Scope | Evidence and reason | Reopen when |
|---|---|---|
| Aligned TT-XLA · ResNet-18 32×32 · level 1, batch two | [Severe direction loss](model-correctness.md#resnet-18-resolution-checks) with only two samples per channel at the final BatchNorm layers. This is an edge case for the current workloads. | A target workload requires this two-sample configuration. |
| TT-XLA · ResNet-18 64×64 levels 0–2 and 224×224 level 1; isolated residual block | [Direction loss](model-correctness.md#resnet-18-resolution-checks) persists at larger sizes. [ReLU probes](operator-results.md#native-backward-diagnostics) show amplification in earlier runs. [Wider partial sums](operator-results.md#aligned-convolution-isolation) also introduced new mask errors. | Training stability or convergence suffers, or new evidence isolates a correctness defect. |
| TT-XLA · AlexNet 224×224 · aligned levels 0–2 and reference level 2 | [Aligned](model-correctness.md#alexnet-training) and [reference](operator-results.md#alexnet-backward-errors) runs show weaker early-layer gradients. Hidden classifier errors precede the first filter in backward. Activation divergence is suspected. | Training stability or convergence suffers, or new evidence isolates a correctness defect. |
| Compiled TT-Crank · AlexNet 224×224 · level 0 | [Crank and aligned XLA](crank.md#native-training-integration) returned identical input and convolution gradients, with no new or worsened elementwise failures. | A matched control shows deterioration, training stability or convergence suffers, or new evidence isolates a correctness defect. |
