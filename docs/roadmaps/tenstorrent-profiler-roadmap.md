# PyTorch training profiler for Tenstorrent Blackhole

## The question we want to answer

When a training step is slow, which line of PyTorch caused the work, what did the compiler turn it into, and which change makes the complete step faster?

Build a profiler that follows a PyTorch module through compilation to its runtime operations and device kernels. Start with small CNNs so each experiment is easy to inspect. Eventually use the same workflow for a masked vision transformer (ViT) and a progressive image codec using finite scalar quantisation (FSQ).

**First deliverable.** A trace and a short report for two identical-shaped convolutions executed twice. A reader should be able to distinguish both layers, both iterations and both training passes, even if they reuse one compiled kernel. Results should be reproducible without buying a P150a. Device performance remains a separate hardware experiment.

## Why this project

We started by asking whether the P150a could train our image model competitively with an RTX 5070 Ti. Peak matrix throughput gives little guidance about an entire training step. Attention, gradients, memory transfers, layout changes and dispatch overhead can all change the result. Earlier images-per-second estimates are hypotheses and should stay out of the benchmark baseline.

Keep the model in standard PyTorch so that the same weights, inputs and loss can run on a CPU reference, NVIDIA hardware and the Tenstorrent backend. Use native TT-Train and TT-NN implementations as references when a particular operation compiles poorly. Preserve the existing compiler and kernel choices as a baseline before changing them.

## First experiments

Use batch size one, fixed shapes, seeded synthetic tensors and a fixed random output gradient. This removes dataset loading, optimisation and loss implementation from the first comparison. A random input with 32 channels represents a feature map within a CNN. The small spatial dimensions minimise simulator work. These are correctness tests, not predictions of throughput for RGB images.

| Test | Model | What would a failure tell us? |
|---|---|---|
| 0 · One convolution | One 1×1 convolution, 32 channels in and out, 8×8 feature map, no bias | Identify the first failure in graph capture, lowering or execution. |
| 1 · Two layers | Two distinct 1×1 convolutions with identical dimensions and a ReLU between them | A shape or kernel hash alone cannot identify which layer caused a launch. |
| 2 · Residual CNN | Two 3×3 convolutions with padding 1 and a skip addition, 32 channels | Exercise neighbourhood reads, padding, branch joins and gradient accumulation. |
| 3 · Image reconstruction | Synthetic 32×32 RGB image, 3×3 convolutions with channels 3 → 32 → 32 → 3, ReLU after the first two | Check RGB layouts, full-resolution outputs, MSE loss and one SGD update. |

If the backend rejects an 8×8 input, record the exact failure, increase to 16×16 or 32×32 and repeat. If a 1×1 convolution lowers to a matmul, report that fact. The 3×3 test will exercise a different lowering. If a backward path is unavailable, keep its error and a minimal reproducer alongside the successful forward trace.

### Reference case for test 1

This snippet specifies the CPU reference. It is a proposed fixture, not a tested Tenstorrent implementation.

```python
import torch
from torch import nn


class TinyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(32, 32, 1, bias=False)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(32, 32, 1, bias=False)

    def forward(self, x):
        return self.conv2(self.relu(self.conv1(x)))


torch.manual_seed(7)
model = TinyCNN().train()
x = torch.randn(1, 32, 8, 8, requires_grad=True)
dy = torch.randn_like(x)

for step in range(2):
    model.zero_grad(set_to_none=True)
    x.grad = None
    y = model(x)
    y.backward(dy)
    # Capture y, x.grad and both weight gradients before the next step.
```

Copy the CPU state, x and dy to each backend. Enabling input gradients exercises the first convolution's input-gradient path. For each tensor record shape, finite-value checks, maximum absolute error and relative L2 error against the reference. Set and record tolerances for the selected precision before comparing variants. Keep the first execution and repeat execution separate. Check any recorded cache status directly.

### What counts as a successful attribution test

- Match the two calls to the correct module paths, even when their shapes and program hashes agree. If fused, record the contributing nodes on a single event.
- Associate each available input-gradient and weight-gradient calculation with its forward layer. Preserve uncertainty when the compiler discards provenance.
- Reconcile raw dispatch counts with the report. Separate source-attributed, compiler-generated and unresolved events. Report unresolved IDs and reasons explicitly.
- Repeat the run and check that each step has distinct invocation IDs while the original layer identities stay stable.
- Show a CPU reference comparison, a graph-to-runtime mapping and an export that can be replayed offline. A CPU-only or synthetic trace alone cannot pass the simulator milestone.

## How to implement the mapping

| Stage | Capture | Main risk |
|---|---|---|
| PyTorch FX and AOTAutograd | Graph and node IDs, module path, call site, tensor metadata, phase and forward origins where available | A module may be called twice or decomposed into several operations. |
| TT-XLA and TT-MLIR | Source locations in StableHLO, TTIR and TT-NN, with the contributing node IDs for each rewrite | Fusion can preserve only one source location. Test at each boundary. |
| Runtime | Compiled operation, execution ID, step, device, phase and dispatch identifiers | A cached program can be invoked many times. Use identifiers scoped to a run. |
| TT-Metal profiling | Operation records, kernel identifiers, available core counts, timings and counters | Launches can overlap. A program hash identifies reusable code, not a particular call. |
| Report | Per-module and per-phase summaries with links back to raw records | Double counting fused operations or hiding overhead behind a source layer. |

Store one record per execution and a separate table linking that execution to zero or more FX nodes. This accommodates both decomposition and fusion. Keep compiler-generated copies, padding, resharding and CPU fallbacks visible. A missing source location alone does not establish that the compiler inserted an operation.

Start with saved traces and small synthetic fixtures for cache hits, repeated calls, missing locations, fusions and malformed records. Check the actual version of the trace format before parsing call IDs. Compare the result with a hand-labelled example. If location markers are ambiguous, instrument the runtime pre/post operation callbacks to record explicit dispatch relationships. Preserve raw files and component versions so later parser changes can be tested offline.

## Development environments

| Environment | What to establish | Evidence to keep |
|---|---|---|
| CPU | Reference outputs and gradients, FX capture, trace parser, attribution logic and report | Fixed inputs and weights, graph snapshots and expected mappings |
| TT-Sim Blackhole | Attempt the real compiler and runtime path on tiny inputs. Verify identities and numerical results when supported. | Version manifest, compiler IR, host events, runtime callbacks and failed reproductions |
| Physical P150a | Calibrate timing, capture counters, identify bottlenecks and validate speedups | Raw traces, warm step latency distribution, images/s, memory usage and numerical checks |
| NVIDIA reference | Compare the same PyTorch model under documented conditions | Identical input and loss, precision settings, batch size, synchronisation and software versions |

TT-Sim can execute Blackhole code, but timing and counter behaviour can differ from silicon. End-to-end TT-XLA CNN training with all profiler records remains an experiment. If the full path fails, test exported executables or a small TT-NN operation separately. Label exactly which portion of the mapping each run proves.

## What the profiler should eventually show

Selecting a layer such as `encoder.2.conv1` should reveal its Python source, shapes, forward work, input gradients, weight gradients, related format conversions and any CPU fallback. On real hardware, add its kernel durations, grid, memory layout, available matrix and vector activity, and per-core imbalance. Show missing counters as unavailable. Report synchronised step time separately from summed kernel duration.

Build the first report as a readable table plus machine-readable event and association files. A dashboard and per-core heatmaps become useful once the raw mappings are dependable.

## From profiling to optimisation

1. **CNNs.** Inspect padding, layout conversions, activation fusion, output sharding and different choices for forward, input gradient and weight gradient. Fix missing or incorrect mappings before interpreting speed.
2. **Transformer blocks.** Introduce LayerNorm, residuals and a 192 → 768 → 192 feed-forward network. Compare matmul grids, blocking, multicast choices and data movement. Check whether a large reduction in the weight gradient warrants split-K.
3. **Masked reconstruction.** Add non-causal attention, patch selection, token restoration and masked loss. At 1024×768 with 16×16 patches, the grid has 3,072 tokens. With 75% masking, the encoder sees 768 and the decoder restores 3,072. Inspect both attention passes for fusion before writing a custom kernel.
4. **Progressive FSQ.** Add quantisation and the straight-through gradient, then residual stages with fixed-shape masks. Test gradients against the intended surrogate. Compare reconstruction quality and training cost across bitrates.
5. **Autotuning.** On a physical board, generate legal alternatives for the measured bottleneck, prune configurations that exceed resource limits and benchmark the remainder. Cache winners by hardware, software revision, operation, shapes, precision and layout. Keep a change only if correctness and complete training-step performance hold up on repeat runs.

**First research question.** How much of a training step can we trace back to the correct PyTorch operations, and how much is spent on moving or rearranging data? Once that is measurable, test whether optimising forward and backward configurations jointly improves throughput over the compiler defaults.

## Technical references

- [TT-Sim Blackhole support and limitations](https://github.com/tenstorrent/ttsim)
- [TT-XLA source metadata propagation at the revision discussed](https://github.com/tenstorrent/tt-xla/blob/9570c9b72d9f8d06409140cb079c57b53ccf88d9/python_package/tt_torch/backend/metadata_propagation.py)
- [TT-MLIR runtime tools and operation callbacks](https://docs.tenstorrent.com/tt-mlir/ttrt.html)
- [TT-NN operation profiler and report fields](https://docs.tenstorrent.com/tt-metal/latest/ttnn/ttnn/profiling_ttnn_operations.html)
