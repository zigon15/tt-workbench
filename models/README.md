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
uv run tt-profile run batchnorm_check --backend cpu --precision bfloat16
```

The profiler prints the run directory containing the inputs, tensors and
comparison report. See [adding a model](../docs/reference.md#adding-a-model)
and [benchmark presets and campaigns](../benchmarks/README.md).

`batchnorm_check` checks two layers' saved statistics, running buffers,
evaluation and gradients in one step. It is excluded from default suites.
See the [expected values](../docs/stack-alignment.md#matched-validation).
