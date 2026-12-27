"""Simulate TT-MLIR and TT-Metal C++ hardware lowering heuristics for ResNet-18 across all sizes & modes.

Ports the exact C++ grid, tile-padding, and parallelization formulas from:
- tt-metal/ttnn/cpp/ttnn/operations/conv/conv2d/conv2d_utils.cpp (determine_parallel_config, determine_conv_config_for_auto_shard)
- tt-metal/ttnn/cpp/ttnn/operations/data_movement/tilize_with_val_padding/device/tilize_with_val_padding_device_operation.cpp
- tt-metal/ttnn/cpp/ttnn/operations/data_movement/permute/device/kernels/dataflow/writer_permute_interleaved_tiled_row_invariant.cpp
- tt-mlir/lib/Dialect/TTIR/Transforms/FlattenSlidingWindow.cpp
"""

import csv
import json
from dataclasses import dataclass
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent / "results"

# Blackhole worker compute grid: 13x10 = 130 worker Tensix cores (140 total Tensix in physical topology)
GRID_X = 13
GRID_Y = 10
WORKER_CORES = GRID_X * GRID_Y  # 130
TOPOLOGY_TENSIX_CORES = 140
TILE_H = 32
TILE_W = 32


def div_up(a: int, b: int) -> int:
    return (a + b - 1) // b


def round_up(a: int, b: int) -> int:
    return div_up(a, b) * b


def find_closest_largest_divisor(num1: int, num2: int, start_divisor: int) -> int:
    d = start_divisor
    while d > 1 and (num1 % d != 0 or num2 % d != 0):
        d -= 1
    return max(1, d)


def find_closest_largest_divisor_with_num_padding(num: int, start_divisor: int) -> int:
    """Exact port of conv2d_utils.cpp:70-78."""
    d = min(start_divisor, max(1, num)) if num > 0 else 1
    d = start_divisor
    padded = round_up(num, d)
    while d > 1 and (padded - num) >= (padded // d):
        d -= 1
        padded = round_up(num, d)
    return max(1, d)


def find_closest_largest_divisor_with_num_padding_and_mult(
    num: int, start_divisor: int, mult: int = 1
) -> int:
    """Exact port of conv2d_utils.cpp:80-90."""
    d = start_divisor
    big_d = d * mult
    padded = round_up(num, big_d)
    while d > 1 and (padded - num) >= (padded // d):
        d -= 1
        big_d = d * mult
        padded = round_up(num, big_d)
    return max(1, d)


@dataclass
class ConvLayerSpec:
    name: str
    stage: str
    c_in: int
    c_out: int
    kernel: int
    stride: int
    padding: int
    h_in: int
    w_in: int

    @property
    def h_out(self) -> int:
        return (self.h_in + 2 * self.padding - self.kernel) // self.stride + 1

    @property
    def w_out(self) -> int:
        return (self.w_in + 2 * self.padding - self.kernel) // self.stride + 1

    @property
    def is_mm_conv(self) -> bool:
        return self.kernel == 1 and self.stride == 1 and self.padding == 0


def resnet18_conv_layers(image_size: int) -> list[ConvLayerSpec]:
    """Build all 20 Conv2d layers of ResNet-18 with exact spatial dimensions for `image_size`."""
    s0 = image_size
    s_stem = (s0 + 2 * 3 - 7) // 2 + 1  # after conv1 (stride 2)
    s1 = (s_stem + 2 * 1 - 3) // 2 + 1  # after maxpool (3x3, stride 2, pad 1)
    s2 = (s1 + 2 * 1 - 3) // 2 + 1  # layer2 output
    s3 = (s2 + 2 * 1 - 3) // 2 + 1  # layer3 output
    s4 = (s3 + 2 * 1 - 3) // 2 + 1  # layer4 output

    return [
        ConvLayerSpec("conv1", "stem", 3, 64, 7, 2, 3, s0, s0),
        # layer1 (4x 3x3, 64->64)
        ConvLayerSpec("layer1.0.conv1", "layer1", 64, 64, 3, 1, 1, s1, s1),
        ConvLayerSpec("layer1.0.conv2", "layer1", 64, 64, 3, 1, 1, s1, s1),
        ConvLayerSpec("layer1.1.conv1", "layer1", 64, 64, 3, 1, 1, s1, s1),
        ConvLayerSpec("layer1.1.conv2", "layer1", 64, 64, 3, 1, 1, s1, s1),
        # layer2 (3x3 stride2, 3x3, 1x1 stride2 downsample, 2x 3x3)
        ConvLayerSpec("layer2.0.conv1", "layer2", 64, 128, 3, 2, 1, s1, s1),
        ConvLayerSpec("layer2.0.conv2", "layer2", 128, 128, 3, 1, 1, s2, s2),
        ConvLayerSpec("layer2.0.downsample.0", "layer2", 64, 128, 1, 2, 0, s1, s1),
        ConvLayerSpec("layer2.1.conv1", "layer2", 128, 128, 3, 1, 1, s2, s2),
        ConvLayerSpec("layer2.1.conv2", "layer2", 128, 128, 3, 1, 1, s2, s2),
        # layer3
        ConvLayerSpec("layer3.0.conv1", "layer3", 128, 256, 3, 2, 1, s2, s2),
        ConvLayerSpec("layer3.0.conv2", "layer3", 256, 256, 3, 1, 1, s3, s3),
        ConvLayerSpec("layer3.0.downsample.0", "layer3", 128, 256, 1, 2, 0, s2, s2),
        ConvLayerSpec("layer3.1.conv1", "layer3", 256, 256, 3, 1, 1, s3, s3),
        ConvLayerSpec("layer3.1.conv2", "layer3", 256, 256, 3, 1, 1, s3, s3),
        # layer4
        ConvLayerSpec("layer4.0.conv1", "layer4", 256, 512, 3, 2, 1, s3, s3),
        ConvLayerSpec("layer4.0.conv2", "layer4", 512, 512, 3, 1, 1, s4, s4),
        ConvLayerSpec("layer4.0.downsample.0", "layer4", 256, 512, 1, 2, 0, s3, s3),
        ConvLayerSpec("layer4.1.conv1", "layer4", 512, 512, 3, 1, 1, s4, s4),
        ConvLayerSpec("layer4.1.conv2", "layer4", 512, 512, 3, 1, 1, s4, s4),
    ]


def simulate_conv_auto_shard(layer: ConvLayerSpec, batch_size: int) -> dict:
    """Port of conv2d_utils.cpp determine_parallel_config + determine_conv_config_for_auto_shard."""
    nhw_out = batch_size * layer.h_out * layer.w_out
    nhw_in = batch_size * layer.h_in * layer.w_in
    out_nhw_ntiles = div_up(nhw_out, TILE_H)
    out_c_ntiles = div_up(layer.c_out, TILE_W)
    in_c_align = 8 if not layer.is_mm_conv else 32

    # 1. HEIGHT_SHARDED candidate
    hs_cores = find_closest_largest_divisor_with_num_padding_and_mult(
        out_nhw_ntiles, WORKER_CORES, 1
    )

    # 2. BLOCK_SHARDED candidate (ROW_MAJOR orientation: x -> channels, y -> nhw)
    bs_nhw = find_closest_largest_divisor_with_num_padding_and_mult(out_nhw_ntiles, GRID_Y, 1)
    in_c_blocks = div_up(layer.c_in, in_c_align)
    bs_c_in = (
        find_closest_largest_divisor_with_num_padding(in_c_blocks, GRID_X)
        if not layer.is_mm_conv
        else find_closest_largest_divisor(out_c_ntiles, in_c_blocks, GRID_X)
    )
    bs_c_out = find_closest_largest_divisor_with_num_padding(out_c_ntiles, GRID_X)
    bs_in_cores = bs_nhw * bs_c_in
    bs_out_cores = bs_nhw * bs_c_out
    bs_max_cores = max(bs_in_cores, bs_out_cores)

    # 3. WIDTH_SHARDED candidate
    in_c_ntiles = div_up(layer.c_in, TILE_W)
    ws_in_cores = find_closest_largest_divisor_with_num_padding(in_c_ntiles, WORKER_CORES)
    ws_out_cores = find_closest_largest_divisor_with_num_padding(out_c_ntiles, WORKER_CORES)
    ws_max_cores = max(ws_in_cores, ws_out_cores)

    # Per-core L1 footprint proxy matching conv2d_utils.cpp:1252-1260 selection behavior
    # HS replicates full weights per core; BS splits weights across bs_c_out & acts across bs_nhw*bs_c_in;
    # WS splits input channels across ws_in_cores (replicates nhw_in).
    weight_bytes = (
        round_up(layer.c_in, in_c_align)
        * layer.kernel
        * layer.kernel
        * round_up(layer.c_out, 32)
        * 2
    )
    act_in_bytes = round_up(nhw_in, 32) * round_up(layer.c_in, in_c_align) * 2
    act_out_bytes = out_nhw_ntiles * out_c_ntiles * 1024 * 2

    # In TT-Metal calculate_L1_usage, HEIGHT_SHARDED buffers full Cin*KwCB + Cout subblock weights per core,
    # whereas BLOCK_SHARDED divides CBs by (bs_c_in, bs_c_out) and WIDTH_SHARDED divides Cin CBs by ws_in_cores.
    hs_l1 = (act_in_bytes // hs_cores) + (act_out_bytes // hs_cores) + (weight_bytes // 2)
    bs_l1 = (
        (act_in_bytes // max(1, bs_in_cores))
        + (act_out_bytes // max(1, bs_out_cores))
        + (weight_bytes // (2 * max(1, bs_c_out)))
    )
    ws_l1 = (
        (act_in_bytes // max(1, ws_in_cores))
        + act_out_bytes
        + (weight_bytes // (2 * max(1, ws_in_cores)))
    )

    chosen_scheme = "HEIGHT_SHARDED"
    chosen_cores = hs_cores
    winning_l1 = hs_l1
    bs_rejected_by_x_gate = False

    if bs_l1 < winning_l1:
        if (
            bs_max_cores >= GRID_X
        ):  # conv2d_utils.cpp:1255 `block.core_count >= compute_grid_size.x`
            chosen_scheme = "BLOCK_SHARDED"
            chosen_cores = bs_max_cores
            winning_l1 = bs_l1
        else:
            bs_rejected_by_x_gate = True

    if ws_l1 < winning_l1 and not layer.is_mm_conv and out_nhw_ntiles <= 2:
        chosen_scheme = "WIDTH_SHARDED"
        chosen_cores = ws_max_cores
        winning_l1 = ws_l1

    # Compare NCHW vs NHWC activation tile counts after this Conv2d (entering BatchNorm/ReLU/Add)
    nchw_tiles = (
        batch_size * layer.c_out * div_up(layer.h_out, TILE_H) * div_up(layer.w_out, TILE_W)
    )
    nhwc_tiles = div_up(nhw_out, TILE_H) * div_up(layer.c_out, TILE_W)
    logical_elems = nhw_out * layer.c_out
    nchw_padding_x = (nchw_tiles * 1024) / logical_elems
    nhwc_padding_x = (nhwc_tiles * 1024) / logical_elems

    # Backward dW weight-gradient 4D (Cout, Cin, 32[Kh], 32[Kw]) padding & Permute NoC writes
    dw_logical_elems = layer.c_out * layer.c_in * layer.kernel * layer.kernel
    dw_4d_tiles = layer.c_out * layer.c_in * div_up(layer.kernel, 32) * div_up(layer.kernel, 32)
    dw_2d_tiles = div_up(layer.c_in * layer.kernel * layer.kernel, 32) * div_up(layer.c_out, 32)
    dw_4d_padding_x = (dw_4d_tiles * 1024) / dw_logical_elems
    pad_rows_per_tile = (32 - (layer.kernel % 32)) % 32
    dw_permute_padding_noc_writes = dw_4d_tiles * pad_rows_per_tile * 2  # 2 width faces per row

    # Proposed 2D (NHW/Cin/Cout + split-K) parallelization core count
    k_tiles = div_up(layer.c_in * layer.kernel * layer.kernel, 32)
    m_tiles = out_nhw_ntiles
    n_tiles = out_c_ntiles
    max_split_k = min(8, k_tiles) if m_tiles * n_tiles < WORKER_CORES else 1
    proposed_2d_cores = min(WORKER_CORES, m_tiles * n_tiles * max_split_k)

    # Logical MACs (2 ops per MAC)
    fwd_flops = 2 * nhw_out * layer.c_out * layer.c_in * layer.kernel * layer.kernel

    return {
        "layer": layer.name,
        "stage": layer.stage,
        "batch_size": batch_size,
        "spatial_in": f"{layer.h_in}x{layer.w_in}",
        "spatial_out": f"{layer.h_out}x{layer.w_out}",
        "c_in": layer.c_in,
        "c_out": layer.c_out,
        "kernel": f"{layer.kernel}x{layer.kernel}",
        "nhw_out": nhw_out,
        "out_nhw_ntiles": out_nhw_ntiles,
        "out_c_ntiles": out_c_ntiles,
        "hs_candidate_cores": hs_cores,
        "bs_candidate_cores": bs_max_cores,
        "ws_candidate_cores": ws_max_cores,
        "bs_rejected_lt13": bs_rejected_by_x_gate,
        "auto_shard_scheme": chosen_scheme,
        "auto_shard_cores": chosen_cores,
        "worker_core_util_pct": round(100.0 * chosen_cores / WORKER_CORES, 1),
        "proposed_2d_splitk_cores": proposed_2d_cores,
        "proposed_core_util_pct": round(100.0 * proposed_2d_cores / WORKER_CORES, 1),
        "nchw_act_tiles": nchw_tiles,
        "nhwc_act_tiles": nhwc_tiles,
        "nchw_padding_mult": round(nchw_padding_x, 2),
        "nhwc_padding_mult": round(nhwc_padding_x, 2),
        "bwd_dw_4d_mb": round(dw_4d_tiles * 2048 / 1e6, 2),
        "bwd_dw_2d_mb": round(dw_2d_tiles * 2048 / 1e6, 2),
        "bwd_dw_4d_padding_mult": round(dw_4d_padding_x, 1),
        "bwd_dw_permute_pad_noc_writes": dw_permute_padding_noc_writes,
        "fwd_mops": round(fwd_flops / 1e6, 3),
    }


def simulate_tilize_1d_heuristic() -> list[dict]:
    """Port of tilize_with_val_padding_device_operation.cpp:74-86."""
    rows = []
    for name, shape in [
        ("num_batches_tracked", (1, 1, 1, 1)),
        ("bn_64_stat_or_param", (1, 1, 1, 64)),
        ("bn_128_stat_or_param", (1, 1, 1, 128)),
        ("bn_256_stat_or_param", (1, 1, 1, 256)),
        ("bn_512_stat_or_param", (1, 1, 1, 512)),
        ("fc_bias_1000", (1, 1, 1, 1000)),
        ("fc_weight_1000x512", (1, 1, 1000, 512)),
    ]:
        out_h = round_up(shape[2], 32)
        out_w = round_up(shape[3], 32)
        num_blocks = (shape[0] * shape[1] * out_h * out_w) // out_w // 32
        tiles_per_row = out_w // 32
        tiles_per_col = out_h // 32
        # Current threshold_row_block = 32 (strictly greater than 32 tiles = 1024 elements!)
        uses_block_wh = tiles_per_row > 32 and (tiles_per_col > 32 or tiles_per_row > tiles_per_col)
        current_cores = (
            min(WORKER_CORES, tiles_per_row * tiles_per_col)
            if uses_block_wh
            else min(WORKER_CORES, num_blocks)
        )
        proposed_cores = min(WORKER_CORES, tiles_per_row * tiles_per_col)
        rows.append(
            {
                "tensor": name,
                "logical_shape": "x".join(map(str, shape)),
                "padded_shape": f"{shape[0]}x{shape[1]}x{out_h}x{out_w}",
                "total_tiles": tiles_per_row * tiles_per_col,
                "num_blocks_rows": num_blocks,
                "tiles_per_row": tiles_per_row,
                "passes_threshold_gt32": uses_block_wh,
                "current_cores": current_cores,
                "proposed_cores": proposed_cores,
            }
        )
    return rows


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    all_conv_rows = []
    scope_summaries = []

    for size in (32, 64, 224):
        for mode, batch in (("inference", 1), ("training", 2)):
            layers = resnet18_conv_layers(size)
            sim_rows = []
            for lyr in layers:
                r = simulate_conv_auto_shard(lyr, batch)
                r["image_size"] = size
                r["mode"] = mode
                sim_rows.append(r)
                all_conv_rows.append(r)

            avg_cores = sum(x["auto_shard_cores"] for x in sim_rows) / len(sim_rows)
            prop_cores = sum(x["proposed_2d_splitk_cores"] for x in sim_rows) / len(sim_rows)
            tot_nchw_tiles = sum(x["nchw_act_tiles"] for x in sim_rows)
            tot_nhwc_tiles = sum(x["nhwc_act_tiles"] for x in sim_rows)
            tot_dw_4d_mb = sum(x["bwd_dw_4d_mb"] for x in sim_rows) if mode == "training" else 0.0
            tot_dw_2d_mb = sum(x["bwd_dw_2d_mb"] for x in sim_rows) if mode == "training" else 0.0
            tot_dw_writes = (
                sum(x["bwd_dw_permute_pad_noc_writes"] for x in sim_rows)
                if mode == "training"
                else 0
            )

            scope_summaries.append(
                {
                    "image_size": size,
                    "mode": mode,
                    "batch_size": batch,
                    "total_fwd_mops": round(sum(x["fwd_mops"] for x in sim_rows), 1),
                    "conv_avg_auto_cores": round(avg_cores, 1),
                    "conv_min_auto_cores": min(x["auto_shard_cores"] for x in sim_rows),
                    "conv_max_auto_cores": max(x["auto_shard_cores"] for x in sim_rows),
                    "conv_avg_proposed_cores": round(prop_cores, 1),
                    "convs_lt_32_cores": sum(1 for x in sim_rows if x["auto_shard_cores"] < 32),
                    "total_nchw_act_tiles": tot_nchw_tiles,
                    "total_nhwc_act_tiles": tot_nhwc_tiles,
                    "nchw_vs_nhwc_tile_ratio": round(tot_nchw_tiles / max(1, tot_nhwc_tiles), 2),
                    "bwd_dw_4d_padded_total_mb": round(tot_dw_4d_mb, 1),
                    "bwd_dw_2d_compact_total_mb": round(tot_dw_2d_mb, 1),
                    "bwd_dw_permute_32b_noc_writes_M": round(tot_dw_writes / 1e6, 2),
                }
            )

    with (RESULTS_DIR / "conv_heuristics_by_size.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_conv_rows[0].keys()))
        w.writeheader()
        w.writerows(all_conv_rows)

    with (RESULTS_DIR / "heuristic_scope_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(scope_summaries[0].keys()))
        w.writeheader()
        w.writerows(scope_summaries)

    tilize_rows = simulate_tilize_1d_heuristic()
    with (RESULTS_DIR / "tilize_1d_heuristic.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(tilize_rows[0].keys()))
        w.writeheader()
        w.writerows(tilize_rows)

    (RESULTS_DIR / "heuristics_simulation.json").write_text(
        json.dumps(
            {
                "scope_summaries": scope_summaries,
                "tilize_1d_heuristic": tilize_rows,
                "conv_layers": all_conv_rows,
            },
            indent=2,
        )
    )

    print("=== HEURISTIC SCOPE SUMMARY ACROSS ALL SIZES & MODES ===")
    for s in scope_summaries:
        print(
            f"  {s['image_size']:3d}x{s['image_size']:<3d} {s['mode']:9s} (B={s['batch_size']}): "
            f"MOps={s['total_fwd_mops']:8.1f} | Conv cores={s['conv_avg_auto_cores']:4.1f} "
            f"[{s['conv_min_auto_cores']:2d}..{s['conv_max_auto_cores']:3d}] -> prop {s['conv_avg_proposed_cores']:5.1f} "
            f"({s['convs_lt_32_cores']}/20 convs <32c) | "
            f"Act tiles NCHW={s['total_nchw_act_tiles']:5d} vs NHWC={s['total_nhwc_act_tiles']:4d} ({s['nchw_vs_nhwc_tile_ratio']:5.2f}x) | "
            f"Bwd dW 4D={s['bwd_dw_4d_padded_total_mb']:6.1f}MB vs 2D={s['bwd_dw_2d_compact_total_mb']:5.1f}MB "
            f"({s['bwd_dw_permute_32b_noc_writes_M']:.1f}M pad writes)"
        )


if __name__ == "__main__":
    main()
