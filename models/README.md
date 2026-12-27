# Models

The `tt-experiments` package supplies the PyTorch models shared by the CPU
reference and TT-Sim workers. The [catalogue](src/tt_experiments/__init__.py)
maps each `experiment` ID to its implementation, input shapes, backward
paths and capture policy. Workers load the selected model on demand.

From the repository root on Linux x86-64 with [uv](https://docs.astral.sh/uv/):

```bash
uv sync --locked
uv run tt-profile options
uv run tt-profile run tiny_mlp --backend cpu --steps 1
```

## Workloads

The first `--size` is the default. Image sizes are in pixels per side.
All models support native backward and `--forward-only`. Batch size is one
except for ResNet-18 training (two).

| Experiment | Sizes | Input and model |
|---|---|---|
| `tiny_cnn` | 8, 16, 32 | 32 channels, two 1×1 convolutions; also supports `--backward matmul` |
| `tiny_mlp` | 128, 32, 64 | Features per vector; hidden width twice the input |
| `alexnet` | 224 | RGB classifier without dropout |
| `resnet18` | 64, 32, 224 | RGB classifier with eight residual blocks; [training limits](../docs/reference.md#resnet-18-inference) |
| `residual_cnn` | 16, 8, 32 | 32 channels, two padded convolutions and a skip connection |
| `encoder_decoder_cnn` | 32, 16, 64 | RGB downsampling, nearest-neighbour upsampling and reconstruction |
| `simple_transformer` | 64, 32, 128 | Features per token; 32 tokens, one two-head encoder block |
| `vit` | 32 | RGB image, 64 patches of 4×4 pixels, two encoder blocks and ten logits |

Both transformers use learned positions, explicit attention, GELU and no dropout.
The key projection omits the shared bias that cancels in softmax. `single_conv`
remains available for individual tests and older captures.

See [adding a model](../docs/reference.md#adding-a-model) and
[benchmark presets](../benchmarks/README.md).
