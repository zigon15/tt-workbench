# Large batch-one training convolutions

AlexNet training in [campaign `04a2a544`](../large-filter-gradient/README.md#validation-results)
failed gradient checks even though forward passed. Earlier CNN diagnostics
showed that small differences before ReLU could cause large gradient errors.
This extension tests whether the same precision changes help AlexNet.

The [TT-XLA patch](tt-xla/01-wide-forward.patch) depends on
[`training-forward`](../training-forward/README.md). It processes independent
groups of 32 output channels to bound the size of each temporary. The
stride-four 11×11 case and larger 3×3 and 5×5 convolutions use the same
FP32 scan and BF16 rounding as the smaller cases. For the classifier it
uses FP32 products and a width sum for the batch-one matrix-vector product
in decomposed `addmm`. AOT still emits the native backward graph.

Use a clean [simulator checkout](../../../docs/reference.md#blackhole-simulator-and-tt-xla):

```sh
uv run tt-profile campaign validate benchmarks/campaigns/native-gradient-validation.json
uv run tt-profile campaign run benchmarks/campaigns/native-gradient-validation.json --background
```

The final stage checks ResNet-18 first, then AlexNet. Compare AlexNet with
the `shards` stage for the combined precision changes. The scan can use
substantial temporary storage and is intended for correctness tests.
Check IR, all strict tensors, gradient quality, timing, fallbacks and
memory. Retire this candidate when the native stack passes the same checks
without it.
