# sdpa-precision · No consistent gain

The [TT-MLIR override](tt-mlir/01-isolate-sdpa-precision.patch) followed
[sdpa-config](../../../fixes/tt-mlir/04-sdpa-config/README.md) and changed only fused
attention. The saved `hifi4-bf16` and `hifi2-bf16` trials disabled FP32
destination accumulation to select streaming v2.

**Performance:** [Simple Transformer 32×64 inference](../../../../docs/optimisations.md#fused-attention-precision)
on the same fused build took 42,215 median TT-Sim cycles at HiFi4/FP32,
42,256 at HiFi4/BF16 and 42,299 at HiFi2/BF16. All passed. Full traces
and screens ranked them differently. No training graph dispatched SDPA.

**Replacement:** Use shared HiFi4/FP32 on the standard reference build. Revisit if kernel
support or longer sequences change the trade-off. Campaign `ed7a275c` on
Workbench `0c29892` recorded the original screens. Use [saved snapshots](../../../README.md#saved-selections)
on that original base for reruns. [Dispatch tests](../../../../tests/test_sdpa_precision.py) cover both
historical settings.
