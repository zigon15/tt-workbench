# Identify Crank compiler mock meshes

**Standard · TT-Crank logging in aligned TT-MLIR · Blackhole TT-Sim.** Keep planning events out of Workbench's execution measurements.

## Problem

Crank restricts messages to `Always`. The log then lacks the Metal initialisation and teardown records used by the [worker log reader](../../../packages/tt-trace/src/tt_trace/worker_log.py). In `f85c4f53`, each recorded forward and backward convolution or matrix multiplication had a second record on another mesh.

## Solution

[Enable Metal messages](tt-mlir/01-mock-mesh.patch) when Crank uses TT-Sim and `TTNN_OP_PROFILER=1`. Respect explicit `TT_LOGGER_TYPES`. Workbench's existing reader identifies mock meshes from their lifecycle, without hardcoded IDs.

## Performance

Untimed, low risk. Extra log I/O may increase host time. No kernel or tensor changes are requested.

## Validation

The [host and trace tests](../../../tests/test_crank_level2.py) cover the default, simulator, profiler and explicit override cases. The [combined capture](../../../docs/crank.md#level-2-scatter-and-compiler-queries) separated 208 planning records across three workloads. Each query mesh was identified from the worker log before filtering.

## Limitations

Previously saved runs without the necessary log messages remain ambiguous.

## Upstream status

Remove when upstream exposes reliable mock mesh identities for profiled simulator runs and the trace tests separate planning from execution while respecting explicit log filters.
