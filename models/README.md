# Models

The `tt-experiments` package supplies the PyTorch models shared by the CPU reference and TT-Sim workers. The [catalogue](src/tt_experiments/__init__.py) maps each `experiment` ID to its implementation, input shapes, backward paths and capture policy. Workers load the selected model on demand.

From the repository root on Linux x86-64 with [uv](https://docs.astral.sh/uv/):

```bash
uv sync --locked
uv run tt-profile options
uv run tt-profile run tiny_mlp --purpose diagnostic --backend cpu --steps 1
```

## Workloads

The first `--size` is the default. Image sizes are in pixels per side. All benchmark models support native backward and `--forward-only`. Batch size is one except for ResNet-18 training (two).

| Experiment | Sizes | Input and model |
|---|---|---|
| `tiny_cnn` | 8, 16, 32 | 32 channels, two 1×1 convolutions; also supports `--backward matmul` |
| `tiny_mlp` | 128, 32, 64 | Features per vector; hidden width twice the input |
| `alexnet` | 224 | RGB classifier without dropout |
| `resnet18` | 64, 32, 224 | RGB classifier with eight residual blocks, seeded random weights and 1,000 classes |
| `residual_cnn` | 16, 8, 32 | 32 channels, two padded convolutions and a skip connection |
| `encoder_decoder_cnn` | 32, 16, 64 | RGB downsampling, nearest-neighbour upsampling and reconstruction |
| `simple_transformer` | 64, 32, 128 | Features per token; 32 tokens, one two-head encoder block |
| `vit` | 32 | RGB image, 64 patches of 4×4 pixels, two encoder blocks and ten logits |

Both transformers use learned positions, explicit attention, GELU and no dropout. The key projection omits the shared bias that cancels in softmax. `single_conv` remains available for individual tests and older captures.

## Layer diagnostics

[Quick checks](../benchmarks/README.md#quick-correctness-checks) use the parent network's seeded parameters and independent inputs and upstream gradients. Only the named submodule runs. Select these explicitly in a profile or suite; they are excluded from Focus, Tune and Full.

| Experiment | Parent layer | Training input |
|---|---|---|
| `resnet18_batchnorm` | ResNet-18 `layer1.0.bn1` | 2×64×8×8 or 2×64×16×16 |
| `resnet18_final_batchnorm` | ResNet-18 `layer4.1.bn2` | 2×512×1×1 or 2×512×2×2 |
| `resnet18_maxpool` | ResNet-18 `maxpool` | 2×64×16×16 or 2×64×32×32 |
| `decoder_upsample` | Encoder-decoder CNN `decoder.0` | 1×32×S×S, S = 8, 16 or 32 |
| `transformer_mlp` | Simple Transformer `block.mlp` | 1×32×64 |
| `vit_mlp` | ViT `blocks.1.mlp` | 1×64×64 |
| `resnet18_block` | ResNet-18 `layer1.0` | 2×64×8×8 or 2×64×16×16 |
| `resnet18_transition` | ResNet-18 `layer3.0` including the stride-2 shortcut | 2×128×8×8 |
| `resnet18_transition_conv` | ResNet-18 `layer3.0.conv1` before BatchNorm and ReLU | 2×128×8×8 |
| `resnet18_projection` | ResNet-18 `layer4.0.downsample.0` | 2×256×2×2 or 2×256×4×4 |
| `resnet18_filter` | ResNet-18 `conv1` | 2×3×224×224 |
| `alexnet_filter` | AlexNet `features.0` | 1×3×224×224 |
| `alexnet_classifier` | AlexNet `classifier.5` | 1×4096 |

Isolating a layer can change layout selection, fusion, saved activations and rounding. A layer passing cannot establish whole-model correctness. Max pooling and upsampling have no parameters. Their strict checks cover the output and input gradient; parameter-gradient quality is unavailable.

The standalone [BF16 rounding check](src/tt_experiments/roundtrip.py) centres 32 inputs near one, rounds to BF16, then scales the residual back to expose lost rounding in the output and the gain gradient. Use the [standard TT-MLIR 06 regression](../patches/fixes/bf16-roundtrip/README.md) to verify the installed reference build.

[Dynamic MLP](../docs/crank.md#exercise-a-graph-break) exercises Python control flow. [BatchNorm](../docs/stack-alignment.md#matched-validation) checks two layers’ saved statistics, running buffers, evaluation and gradients in one training step with batch size two.

## Backward paths

Native ResNet-18 training [checks](../docs/campaigns.md#numerical-checks) logits, input gradients and all 62 parameter gradients. The final BatchNorm sees eight samples per channel at 64×64 and two at 32×32, where rounding can amplify [gradient differences](../docs/operator-results.md#native-backward-diagnostics).

For `tiny_cnn` and `single_conv`, the optional matmul path rewrites batch-one, ungrouped, bias-free 1×1 convolution gradients as `Wᵀ @ dy` and `dy @ xᵀ` with flattened spatial dimensions. This can bypass a reader buffer limit but changes the measured work.

## Capture policy

New `ModelSpec` entries define `channels` for images or `tokens` for sequences. The first size and backward path are defaults. `CapturePolicy` sets RAM and profiler buffer requirements; heavy training requires `serial_training=True`.
