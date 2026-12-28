# Large batch-one training convolutions

This [TT-XLA extension](tt-xla/01-wide-forward.patch) requires
[training-forward](../training-forward/README.md). It groups 32 output
channels per temporary for stride-four 11×11 and larger 3×3 and 5×5
convolutions. Classifier `addmm` uses FP32 products and a width reduction.
AOTAutograd retains native backward. The scan can use substantial memory.

**Performance:** No isolated result. Compare AlexNet `roundtrip` and `ordered` in the
[native gradient campaign](../../../benchmarks/campaigns/native-gradient-validation.json)
for the combined precision changes. The [original gradient failures](../../candidates/large-filter-gradient/README.md#validation-results)
remain unresolved.
