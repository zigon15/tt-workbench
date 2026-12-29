# Candidate correctness fixes

These reference-stack candidates are independent and opt-in. Each applies
to the standard sources. Builds, numerical checks, performance and memory
measurements are pending.

| Set | Change |
|---|---|
| [tracy-env-init](tracy-env-init/README.md) | Finish Torch plugin environment setup before loading PJRT. |
| [conv-padding-order](conv-padding-order/README.md) | Preserve TTNN Conv2d padding order in TT-MLIR queries. |
| [conv-halo-capacity](conv-halo-capacity/README.md) | Split batches when one output tile spans too many halo pages. |

Use `--candidate SET` in an [isolated build](../README.md#isolated-builds).
Follow the [patch decision rules](../../AGENTS.md#patch-decisions).
See the [aligned standard series](../fixes/aligned/README.md),
[retired experiments](../archive/README.md) and [original CNN manifest](aligned-cnn/README.md).

## Transposed matmul diagnostic

The [transposed matmul regression](test_matmul_transpose_shards.py) is a
standalone test for the [level 2 training failure](../../docs/optimisations.md#level-2-transformer-gradients).
Host pytest checks the exact BF16 oracle. For device checks, mount the file
in the reference TT-Metal `tests/ttnn/unit_tests/operations/matmul/` directory
in a disposable container with the Blackhole simulator and standard build.
Set `TEST_TTNN_TRANSPOSE=1` and run the mounted file with `pytest -k mcast_left_operand`
to use TT-Metal's `device` fixture. No optional patch is required.
