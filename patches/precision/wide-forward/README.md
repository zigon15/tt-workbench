# Large batch-one training convolutions

**Opt-in · reference TT-XLA.** Requires [training-forward](../training-forward/README.md).

## Problem

The ordered forward path builds an explicit tensor of products. Its size grows with the number of output channels and can exceed the base rewrite's product limit.

## Solution

The [extension](tt-xla/01-wide-forward.patch) groups 32 output channels per temporary for stride-four 11×11 and larger 3×3 and 5×5 convolutions. Classifier `addmm` uses FP32 products and a width reduction. AOTAutograd retains native backward. Splitting independent output channels preserves the order of each dot product. The rewrite concatenates the blocks, adds any bias in FP32 and converts to BF16.

## Performance

**Unmeasured · high risk.** Smaller individual product tensors can reduce peak scratch space, but each block adds scan work and the join can require another allocation. The live peak depends on compiler scheduling.

## Limitations

Convolutions must feed ReLU and use batch one, ungrouped BF16, unit dilation, stride 1 or 4 and a multiple of 32 output channels up to 384. The window count times input channels and kernel area is capped at 1.2 million.

## Validation

The patch includes `test_wide_forward.py`. No isolated device result establishes its effect on gradients. The [native gradient campaign](../../../benchmarks/campaigns/native-gradient-validation.json) now covers ResNet-18. The [AlexNet workaround](../../archive/candidates/large-filter-gradient/README.md#validation-results) was retired with unresolved gradient failures.
