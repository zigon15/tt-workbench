# Notes

## Compiler correctness

- [ ] [Investigate transposed block-sharded matmul in ViT and Simple Transformer](#level-2-transformer-training-failure).
- [ ] Investigate the encoder-decoder CNN startup crash (`ba0caf44`, exit
  139). The Tracy symbol thread faulted in `getenv` before the first step.
  Check whether `torch_plugin_tt` sets `XLA_STABLEHLO_COMPILE` while the
  PJRT shutdown hook loads Tracy. The concurrent write is unconfirmed.
- [ ] Resolve the [AlexNet circular-buffer limit and CNN gradient discrepancies](next_steps.md#remaining-correctness-work).

## Workbench

- [ ] Compare [isolated](../campaigns.md#isolated-execution) and original
  TT-Sim captures at matched settings. Verify fixtures, builds, strict CPU
  checks, dispatches and device cycles.
- [ ] Measure peak RAM and swap during [streaming report generation](../campaigns.md#report-recovery)
  on a large ResNet-18 trace. The interrupted report reached about 32 GiB
  against a 29.1 GiB reservation.
- [ ] Validate the [shared queue](../campaigns.md#overlapping-captures) on
  TT-Sim. Compare worker utilisation, time to first inference comparison,
  total duration and ETA accuracy with ordered stages.
- [ ] Investigate asynchronous reporting with separate memory accounting.
  Keep heavy training exclusive until memory pressure is understood.
- [ ] Automate compiler cache retention. Protect active and paused builds,
  preserve source revisions and verify saved patch snapshots before removal.
- [ ] [Group all Tenstorrent worktrees under `~/dev/tenstorrent/`](#tenstorrent-worktree-layout).

## Tenstorrent worktree layout

Use `~/dev/tenstorrent/` as a self-contained parent for the main checkout,
development, managed benchmark and TT-Crank worktrees. Keep them as peers
inside that directory so changes in one checkout stay outside the others.

Schedule the move when campaigns are idle. Update the managed workspace
path and registration, repair Git worktree links, and verify Python
environments, compiler paths, Podman mounts and access to the shared run
store. Preserve local edits, pinned revisions and paused campaigns.

## Trace Explorer: Chip / NoC

- [ ] Check why hovering over a core appears to highlight direct connections
  on the green arrows but whole paths on the purple arrows. Apply the same
  rules to NoC 0 and NoC 1, including multicast transfers.
- [ ] Show direct inputs and outputs immediately. Let users choose incoming,
  outgoing or both (default), and a maximum depth of 1 (default), 2, 3, 4
  or all. Count core-to-core transfers; intermediate routers do not add depth.
- [ ] For depths above 1, offer progressive expansion (on by default). Reveal
  one further level every 2 seconds while hovering, adjustable from 0.5 to 5
  seconds. Fade deeper connections, avoid cycles and reset on hover change.
  With expansion off, show the selected depth immediately.
- [ ] Add a Map Settings toggle for core, link and arrow tooltips (default
  off). Keep highlights and animated pulses visible either way.
- [ ] Label the bottom slider's current mode **Transfer** (default): step
  through individual commands in the filtered dispatch. Keep **Show all**.
  Add **Flow** to group commands by source, destinations and NoC, and **Time**
  to scrub recorded timestamps with an adjustable window and playback speed.

The current pulses illustrate direction. Keep the hover delay independent
of recorded time. Treat deeper connections as possible paths; establishing
data dependencies requires evidence such as timing and memory addresses.

## Level 2 Transformer training failure

**Suspected shared defect:** TT-NN may read the wrong tiles when the left
operand of a weight-gradient matmul is block-sharded in L1 and `transpose_a`
is true. Confirm with an isolated operator test before attributing the failures.

### Reproduction

Reference TT-XLA Performance, batch 1, sequence length 32, width 64, seed 7,
BF16, HiFi4 and FP32 accumulation. Compare the [historical training levels](../optimisations.md#focus-training-levels)
with the standard build in Full campaign `5adf0a36` (suite `ba0caf44`).
Level 1 passed historically. Both level 2 controls (`5ba0136f`, `ba0caf44`)
used the same model, fixture and CPU reference hashes and reproduced the
same failure on all three measured steps:

- `block.mlp.0.weight.grad`: cosine **0.482300**, relative L2 **87.64%**
  (strict limit 4%).
- Aggregate parameter-gradient cosine **0.906902**. The current forward
  output passes, with CPU cosine **0.999991**.

All 72 applicable dispatches reported HiFi4 and FP32 accumulation in each
control. The [binary activation fusion failure](../optimisations.md#fusion-experiments)
affects `block.mlp.2.weight.grad` separately. In level 1 suite `91bc796b`,
the first MLP weight gradient used interleaved DRAM with `transpose_a=true`
and passed (cosine 0.999978). Level 2 dispatch `4649984` used block-sharded L1.

### ViT evidence

In `ba0caf44:vit` (32×32, 64 tokens), forward cosine was 0.999980 but
aggregate parameter-gradient cosine was 0.060936 on measured step 1.
Both blocks' first MLP weight gradients had near-zero cosine and norms
79.79× and 73.24× the CPU values. The corresponding bias cosines exceeded
0.99997. Both MLP weights and the attention projection in each block, plus
the embedding weight, used the same transposed block-sharded reader as
Simple Transformer. Five smaller ViT gradient failures remain unexplained.
Both training controls exceeded their 4 GiB reservations: Simple Transformer
peaked at 4.02 GiB and ViT at 4.46 GiB. The new single-worker MLP diagnostics
reserve 5 GiB each; their peak memory is unmeasured.

For `blocks.1.mlp.0.weight.grad`, TTIR explicitly transposes the 64×128
incoming gradient before multiplying by the saved 64×64 input. TTNN folds
the transpose into matmul. NoC dispatch `10223616` places 32×64 shards
on a 2×2 grid (physical x=1–2, y=2–3). Matmul `10224640` then multicasts
4,096 bytes each from (1,2), (1,3), (1,4) and (1,5) on NoC 1. Two senders
lie outside the input grid. The trace records core coordinates; the values
read remain unknown.

### Compiler path

On the [reference stack](../../revisions.lock), PJRT defaults
`experimental_enable_permute_matmul_fusion` to true. TT-MLIR's
`PermuteMatmulFusionPattern` folds a last-two-axis swap into `transpose_a`.
`MatmulOp::getOpConstraints` passes this flag and the proposed layouts to
the op model. ViT has an explicit 2D multicast program in TTNN IR; Simple
Transformer leaves selection to TT-NN. Both use the same reader at runtime.

TT-NN's `matmul.cpp` delegates the transpose to the 2D program.
`matmul_multicore_reuse_mcast_2d_program_factory.cpp` passes transpose
strides to the interleaved reader. With block sharding and `transpose_mcast=false`,
it assigns sender IDs by logical x within each output row.
`reader_bmm_tile_layout_in0_sender_receiver_padding_block_sharded.cpp`
selects the sender by reduction block and reads its local shard. Transposing
each tile cannot reorder tiles across cores.

For ViT's 64×128 case, the first output tile row needs input tiles (0,0)
and (1,0) in (row, column) order. A local 32×64 read at the first sender
would supply (0,0) and (0,1). The test labels predict tile starts **1, 129**
for the correct result versus **1, 33** for that read. This prediction
does not depend on values outside the input grid.

### Investigation

1. Run the [direct TT-NN cases](../../patches/candidates/README.md) on
   the standard build. Compare `dW = dYᵀ @ X` with interleaved, explicitly
   transposed and untransposed controls. Confirm input readback first.
2. Run the [MLP checks](../../benchmarks/README.md#quick-correctness-checks)
   with and without permute fusion. Verify the actual lowering and first
   divergent tensor. A passing isolated layer may have a different layout.
3. If confirmed, consider a generic `matmul-transpose-shards` candidate
   that rejects unsupported layouts during validation so the compiler can
   select an interleaved input. Verify both models with strict CPU output
   and gradient checks. Measure conversion, memory and cycle costs and
   check unaffected paths before any promotion decision.
