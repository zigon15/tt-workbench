# Candidate correctness fixes

These reference-stack candidates are independent and opt-in. Each applies
to the standard sources. See each set for verification and limitations.

| Set | Change | Verification |
|---|---|---|
| [tracy-env-init](tracy-env-init/README.md) | Finish Torch plugin environment setup before loading PJRT. | Ordering passed; pre-existing gradient mismatch |
| [conv-padding-order](conv-padding-order/README.md) | Preserve TTNN Conv2d padding order in TT-MLIR queries. | Layer passed; unchanged cycles |
| [conv-halo-capacity](conv-halo-capacity/README.md) | Split batches when one output tile spans too many halo pages. | Compilation restored; weight gradient failed |

Use `--candidate SET` in an [isolated build](../README.md#isolated-builds).
Follow the [patch decision rules](../../AGENTS.md#patch-decisions).
See the [aligned standard series](../fixes/aligned/README.md),
[retired experiments](../archive/README.md) and [original CNN manifest](aligned-cnn/README.md).

## Convolution regressions

Use disposable copies of the reference compiler tree in its TT-XLA CI
image. Apply just the test hunks for the control. For `TestOpModelLib`,
enable `TTMLIR_ENABLE_TESTS` in the TT-MLIR build. Set `TT_METAL_RUNTIME_ROOT`
to TT-Metal, `TT_METAL_MOCK_CLUSTER_DESC_PATH` to its
`tt_metal/third_party/umd/tests/cluster_descriptor_examples/blackhole_P150.yaml`
and `TT_METAL_SLOW_DISPATCH_MODE=1`. Only constraint queries work in this mode.

Compile the [page](test_conv_halo.cpp) and [padding](test_conv_padding.cpp)
checks with Clang C++20 and `SPDLOG_FMT_EXTERNAL`. From TT-Metal include
`build_Release/include`, its `metalium-thirdparty` and `tracy` subdirectories,
and `ttnn/cpp`. Link `-l:_ttnncpp.so -ltt_metal -ltt_stl -lfmt` with
`build_Release/lib` on the link and runtime library paths.

## Transposed matmul diagnostic

The [transposed matmul regression](test_matmul_transpose_shards.py) is a
standalone test for the [level 2 training failure](../../docs/optimisations.md#level-2-transformer-gradients).
Host pytest checks the exact BF16 oracle. For device checks, mount the file
in the reference TT-Metal `tests/ttnn/unit_tests/operations/matmul/` directory
in a disposable container with the Blackhole simulator and standard build.
Set `TEST_TTNN_TRANSPOSE=1` and run the mounted file with `pytest -k mcast_left_operand`
to use TT-Metal's `device` fixture. No optional patch is required.
