"""Extract per-pass, per-operation, core-bucket, and root-cause stats from TT-Sim ResNet-18 runs."""

import argparse
import csv
import json
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
DEFAULT_BASELINE_RUN = (
    WORKSPACE / "output/runs/suites/2026-12-26_18-31-26Z_default_ff6484ca/models/resnet18"
)
RESULTS_DIR = Path(__file__).resolve().parent / "results"


def parse_kernel_spans(
    run_dir: Path, cache_dir: Path
) -> dict[tuple[int, int], tuple[int, int | None, int | None]]:
    """Fast extraction of BRISC/NCRISC/TRISC kernel spans from profile_log_device.csv."""
    csv_path = run_dir / "traces/metal/.logs/profile_log_device.csv"
    if not csv_path.is_file():
        return {}

    cache_dir.mkdir(parents=True, exist_ok=True)
    run_tag = run_dir.name if run_dir.name != "resnet18" else f"{run_dir.parents[1].name}_resnet18"
    zones_csv = cache_dir / f"{run_tag}_kernel_zones.csv"

    if not zones_csv.is_file() or zones_csv.stat().st_size < 200:
        with zones_csv.open("w") as out:
            with csv_path.open() as inp:
                _ = inp.readline()
                out.write(inp.readline())
            subprocess.run(
                [
                    "grep",
                    "-F",
                    "-e",
                    "BRISC-KERNEL",
                    "-e",
                    "NCRISC-KERNEL",
                    "-e",
                    "TRISC-KERNEL",
                    str(csv_path),
                ],
                stdout=out,
                env={"LC_ALL": "C"},
                check=False,
            )

    markers: dict[tuple[int, int], dict[tuple[int, int, str], dict[str, int]]] = defaultdict(dict)
    incomplete: set[tuple[int, int]] = set()
    with zones_csv.open() as f:
        header = [h.strip() for h in f.readline().strip().split(",")]
        if "PCIe slot" not in header:
            return {}
        idx_slot = header.index("PCIe slot")
        idx_cx = header.index("core_x")
        idx_cy = header.index("core_y")
        idx_risc = header.index("RISC processor type")
        idx_time = header.index("time[cycles since reset]")
        idx_host = header.index("run host ID")
        idx_zone = header.index("zone name")
        idx_type = header.index("type")
        for line in f:
            parts = line.split(",")
            if len(parts) <= idx_type:
                continue
            zone = parts[idx_zone].strip()
            if zone not in ("BRISC-KERNEL", "NCRISC-KERNEL", "TRISC-KERNEL"):
                continue
            try:
                key = (int(parts[idx_slot]), int(parts[idx_host]))
                tick = int(parts[idx_time])
                core = (int(parts[idx_cx]), int(parts[idx_cy]), parts[idx_risc].strip())
                phase = parts[idx_type].strip()
            except ValueError:
                continue
            pair = markers[key].setdefault(core, {})
            if tick < 0 or not core[2] or phase not in ("ZONE_START", "ZONE_END") or phase in pair:
                incomplete.add(key)
                continue
            pair[phase] = tick

    spans = {}
    for key, cores in markers.items():
        starts = [pair["ZONE_START"] for pair in cores.values() if "ZONE_START" in pair]
        if not starts:
            continue
        complete = key not in incomplete and all(
            len(pair) == 2 and pair["ZONE_END"] > pair["ZONE_START"] for pair in cores.values()
        )
        end = max(pair["ZONE_END"] for pair in cores.values()) if complete else None
        spans[key] = (min(starts), end, (end - min(starts)) if end is not None else None)
    return spans


def extract_module_tag(location: str) -> str:
    if "|" not in location:
        return ""
    mods = [s for s in location.split("|") if "[" in s and "]" in s]
    return mods[-1] if mods else ""


def classify_forward_event(idx_in_pass: int, r: dict, training: bool) -> str:
    op = r["operation"]
    mod = r["module_tag"]
    in0 = r["in_shapes"][0] if r["in_shapes"] else {}

    if (
        training
        and idx_in_pass < 60
        and op == "UntilizeWithUnpaddingDeviceOperation"
        and r["active_cores"] == 1
    ):
        return "BN_State_1Core_Boundary_Untilize"
    if (
        training
        and op == "TilizeWithValPaddingDeviceOperation"
        and r["active_cores"] == 1
        and in0.get("Y") == "1[1]"
    ):
        return "BN_State_1Core_Boundary_Tilize"
    if "BatchNorm" in mod:
        if op == "BatchNormOperation":
            return "BN_Normalize_Kernel"
        if op in ("RunningStatistics", "CopyDeviceOperation"):
            return "BN_Dummy_RunningStats_Copy"
        if (
            op in ("FillPadDeviceOperation", "ReduceDeviceOperation", "PermuteDeviceOperation")
            and idx_in_pass >= 60
        ):
            return "BN_TwoPass_MeanVar_Decomposition"
        if op == "ReshapeViewDeviceOperation":
            return "BN_Stat_Reshape_And_XLA_EMA"
        if op in ("BinaryNgDeviceOperation", "UnaryDeviceOperation", "TypecastDeviceOperation"):
            return (
                "BN_TwoPass_MeanVar_Decomposition"
                if in0.get("W") in ("1[1]", "2[2]")
                and str(in0.get("Z", "")).split("[")[0] in ("64", "128", "256", "512")
                and in0.get("W") == "2[2]"
                else "BN_Stat_Reshape_And_XLA_EMA"
            )
    if op == "Conv2dDeviceOperation":
        return "Conv2d_Math_Kernel"
    if op in ("InterleavedToShardedDeviceOperation", "ShardedToInterleavedDeviceOperation"):
        return "Conv_Pool_DRAM_L1_Reshard"
    if op in ("HaloDeviceOperation", "MoveDeviceOperation"):
        return "Conv_Pool_L1_Halo_Move"
    if op == "Pool2D":
        return "MaxPool2d_Kernel"
    if op == "MatmulDeviceOperation":
        return "Classifier_Matmul_Kernel"
    if op in (
        "PermuteDeviceOperation",
        "ReshapeViewDeviceOperation",
        "UntilizeWithUnpaddingDeviceOperation",
        "UntilizeCodegenDeviceOperation",
        "TilizeDeviceOperation",
        "TilizeWithValPaddingDeviceOperation",
    ):
        return "NCHW_NHWC_Layout_PingPong"
    if "ReLU" in mod or op == "UnaryDeviceOperation":
        return "Standalone_ReLU_Unary"
    return "Residual_Add_Bias_GlobalAvgPool"


def classify_backward_event(r: dict) -> str:
    op = r["operation"]
    in0 = r["in_shapes"][0] if r["in_shapes"] else {}
    out0 = r["out_shapes"][0] if r["out_shapes"] else {}

    is_weight_tile_explosion = False
    for sh in (in0, out0):
        w_dim = int(str(sh.get("W", "0")).split("[")[0] or 0)
        z_dim = int(str(sh.get("Z", "0")).split("[")[0] or 0)
        y_str = str(sh.get("Y", ""))
        if (w_dim >= 64 and z_dim >= 3 and y_str in ("32[3]", "32[1]", "32[7]")) or (
            z_dim >= 192 and y_str in ("32[3]", "32[7]")
        ):
            is_weight_tile_explosion = True

    if is_weight_tile_explosion and op in (
        "PermuteDeviceOperation",
        "UntilizeWithUnpaddingDeviceOperation",
        "ReshapeViewDeviceOperation",
        "TilizeWithValPaddingDeviceOperation",
        "SliceDeviceOperation",
    ):
        return "Bwd_Weight_32x32_TilePadding_Explosion"
    if op == "Conv2dDeviceOperation":
        return "Bwd_Conv2d_dX_dW_Math_Kernel"
    if op in ("InterleavedToShardedDeviceOperation", "ShardedToInterleavedDeviceOperation"):
        return "Bwd_Conv2d_DRAM_L1_Reshard"
    if op in ("HaloDeviceOperation", "MoveDeviceOperation"):
        return "Bwd_Conv2d_L1_Halo_Move"
    if op in (
        "PermuteDeviceOperation",
        "ReshapeViewDeviceOperation",
        "UntilizeWithUnpaddingDeviceOperation",
        "UntilizeCodegenDeviceOperation",
        "TilizeWithValPaddingDeviceOperation",
        "TilizeDeviceOperation",
        "TransposeDeviceOperation",
    ):
        if (r["active_cores"] or 0) == 1:
            return "Bwd_1Core_BN_Grad_Tilize_Untilize"
        return "Bwd_NCHW_NHWC_Layout_PingPong"
    if op in (
        "BinaryNgDeviceOperation",
        "ReduceDeviceOperation",
        "FillPadDeviceOperation",
        "TernaryDeviceOperation",
        "TypecastDeviceOperation",
    ):
        return "Bwd_Decomposed_BN_ReLU_Add_Grads"
    return f"Bwd_Other_{op.replace('DeviceOperation', '')}"


def analyze_run(run_dir: Path, label: str = "") -> dict:
    manifest = json.loads((run_dir / "manifest.json").read_text())
    events = json.loads((run_dir / "reports/events.json").read_text())
    noc_path = run_dir / "reports/noc.json"
    noc_by_id = {}
    if noc_path.is_file():
        with noc_path.open() as f:
            for r in json.load(f):
                noc_by_id[r["event_id"]] = {
                    "active_cores": r.get("active_cores"),
                    "total_cores": r.get("total_cores"),
                    "ticks": r.get("ticks"),
                    "payload_bytes": sum(n["bytes"] for n in r.get("networks", [])),
                }

    cache_dir = WORKSPACE / "output/investigation/cache"
    spans = parse_kernel_spans(run_dir, cache_dir)
    training = manifest.get("backward", "native") != "none"
    opt_level = manifest.get("optimizations", {}).get("optimization_level", 0)
    size = manifest.get("size", 32)
    batch_size = manifest.get("batch_size", 2 if training else 1)

    compact = []
    for idx, e in enumerate(events):
        key = (e.get("device"), e.get("dispatch_id"))
        st, en, dur = spans.get(key, (None, None, None))
        nc = noc_by_id.get(e["id"], {})
        compact.append(
            {
                "idx": idx,
                "step": e["step"],
                "phase": e["phase"],
                "operation": e["operation"],
                "start_cycle": st,
                "end_cycle": en,
                "cycles": dur,
                "active_cores": nc.get("active_cores"),
                "total_cores": nc.get("total_cores") or 140,
                "payload_bytes": nc.get("payload_bytes", 0),
                "in_shapes": [t.get("shape") for t in e.get("input_tensors", [])],
                "out_shapes": [t.get("shape") for t in e.get("output_tensors", [])],
                "module_tag": extract_module_tag(e.get("location", "")),
            }
        )

    # Pick steady-state measured step (last step)
    steps_present = sorted({r["step"] for r in compact})
    steady_step = steps_present[-1]
    phases_present = ["forward", "backward"] if training else ["forward"]

    pass_summaries = []
    core_histograms = []
    op_breakdowns = []
    attributions = []

    buckets = [
        ("1 core", lambda c: c == 1),
        ("2-4 cores", lambda c: 2 <= c <= 4),
        ("5-8 cores", lambda c: 5 <= c <= 8),
        ("9-16 cores", lambda c: 9 <= c <= 16),
        ("17-32 cores", lambda c: 17 <= c <= 32),
        ("33-64 cores", lambda c: 33 <= c <= 64),
        ("65-109 cores", lambda c: 65 <= c <= 109),
        ("110-130 cores", lambda c: c >= 110),
    ]

    for step in steps_present:
        for phase in phases_present:
            rows = [r for r in compact if r["step"] == step and r["phase"] == phase]
            if not rows:
                continue
            timed = [r for r in rows if r["cycles"] is not None]
            tot_cyc = sum(r["cycles"] for r in timed)
            starts = [r["start_cycle"] for r in rows if r["start_cycle"] is not None]
            ends = [r["end_cycle"] for r in rows if r["end_cycle"] is not None]
            wall_span = (max(ends) - min(starts)) if (starts and ends) else None
            cores_known = [r for r in rows if r["active_cores"] is not None]
            avg_cores = (
                sum(r["active_cores"] for r in cores_known) / len(cores_known)
                if cores_known
                else None
            )
            low_cores_lt110 = sum(1 for r in cores_known if r["active_cores"] < 110)
            low_cores_le16 = sum(1 for r in cores_known if r["active_cores"] <= 16)
            one_core = sum(1 for r in cores_known if r["active_cores"] == 1)

            # Match benchmark sample padding_pct if available
            bench_sample = next(
                (
                    s
                    for s in manifest.get("benchmark", {}).get("samples", [])
                    if s.get("step") == step and s.get("phase") == phase
                ),
                {},
            )

            pass_summaries.append(
                {
                    "label": label or manifest["run_id"],
                    "run_id": manifest["run_id"],
                    "mode": "training" if training else "inference",
                    "size": size,
                    "batch_size": batch_size,
                    "opt_level": opt_level,
                    "step": step,
                    "is_steady": step == steady_step,
                    "phase": phase,
                    "dispatches": len(rows),
                    "timed_dispatches": len(timed),
                    "dispatch_cycles": tot_cyc,
                    "wall_span_cycles": wall_span,
                    "gap_or_overflow_cycles": (wall_span - tot_cyc)
                    if wall_span is not None
                    else None,
                    "payload_mb": round(sum(r["payload_bytes"] for r in rows) / 1e6, 2),
                    "avg_active_cores": round(avg_cores, 2) if avg_cores is not None else None,
                    "core_pct": round(bench_sample.get("core_pct") or 0.0, 2),
                    "padding_pct": round(bench_sample.get("padding_pct") or 0.0, 2),
                    "steps_1_core": one_core,
                    "steps_le16_cores": low_cores_le16,
                    "steps_lt110_cores": low_cores_lt110,
                }
            )

            if step != steady_step:
                continue

            # Core histogram for steady step
            for bname, pred in buckets:
                brows = [r for r in rows if pred(r["active_cores"] or 0)]
                bc = sum(r["cycles"] or 0 for r in brows)
                top_ops = ", ".join(
                    f"{op.replace('DeviceOperation', '')}({cnt})"
                    for op, cnt in Counter(r["operation"] for r in brows).most_common(3)
                )
                core_histograms.append(
                    {
                        "label": label or manifest["run_id"],
                        "mode": "training" if training else "inference",
                        "size": size,
                        "opt_level": opt_level,
                        "phase": phase,
                        "core_bucket": bname,
                        "dispatches": len(brows),
                        "dispatch_pct": round(100.0 * len(brows) / len(rows), 2),
                        "cycles": bc,
                        "cycle_pct": round(100.0 * bc / tot_cyc, 2) if tot_cyc else 0.0,
                        "top_operations": top_ops,
                    }
                )

            # Operation breakdown for steady step
            by_op = defaultdict(list)
            for r in rows:
                by_op[r["operation"]].append(r)
            for op, orows in sorted(
                by_op.items(), key=lambda kv: -sum(x["cycles"] or 0 for x in kv[1])
            ):
                oc = sum(x["cycles"] or 0 for x in orows)
                cvals = [x["active_cores"] or 0 for x in orows]
                op_breakdowns.append(
                    {
                        "label": label or manifest["run_id"],
                        "mode": "training" if training else "inference",
                        "size": size,
                        "opt_level": opt_level,
                        "phase": phase,
                        "operation": op,
                        "dispatches": len(orows),
                        "dispatch_pct": round(100.0 * len(orows) / len(rows), 2),
                        "cycles": oc,
                        "cycle_pct": round(100.0 * oc / tot_cyc, 2) if tot_cyc else 0.0,
                        "avg_cycles": oc // len(orows),
                        "avg_cores": round(sum(cvals) / len(cvals), 1),
                        "min_cores": min(cvals),
                        "max_cores": max(cvals),
                        "payload_mb": round(sum(x["payload_bytes"] for x in orows) / 1e6, 2),
                    }
                )

            # Root-cause attribution for steady step
            gaps = [
                rows[i]["start_cycle"] - rows[i - 1]["end_cycle"]
                for i in range(1, len(rows))
                if rows[i]["start_cycle"] and rows[i - 1]["end_cycle"]
            ]
            med_gap = sorted(gaps)[len(gaps) // 2] if gaps else 1150

            cat_agg = defaultdict(lambda: [0, 0, 0, []])
            for i, r in enumerate(rows):
                cat = (
                    classify_forward_event(i, r, training)
                    if phase == "forward"
                    else classify_backward_event(r)
                )
                cyc = r["cycles"]
                next_gap = None
                if i + 1 < len(rows) and rows[i + 1]["start_cycle"] is not None:
                    if r["end_cycle"] is not None:
                        next_gap = rows[i + 1]["start_cycle"] - r["end_cycle"]
                    elif r["start_cycle"] is not None:
                        next_gap = (rows[i + 1]["start_cycle"] - r["start_cycle"]) - med_gap
                true_cyc = cyc or 0
                if cyc is None and next_gap is not None:
                    true_cyc = max(0, next_gap)
                elif next_gap is not None and next_gap > 100000:
                    true_cyc = (cyc or 0) + (next_gap - med_gap)

                cat_agg[cat][0] += 1
                cat_agg[cat][1] += cyc or 0
                cat_agg[cat][2] += true_cyc
                cat_agg[cat][3].append(r["active_cores"] or 0)

            tot_true = sum(v[2] for v in cat_agg.values())
            for cat, (cnt, tcyc, wcyc, clist) in sorted(cat_agg.items(), key=lambda kv: -kv[1][2]):
                attributions.append(
                    {
                        "label": label or manifest["run_id"],
                        "mode": "training" if training else "inference",
                        "size": size,
                        "opt_level": opt_level,
                        "phase": phase,
                        "category": cat,
                        "dispatches": cnt,
                        "dispatch_pct": round(100.0 * cnt / len(rows), 2),
                        "timed_cycles": tcyc,
                        "timed_cycle_pct": round(100.0 * tcyc / tot_cyc, 2) if tot_cyc else 0.0,
                        "true_kernel_cycles": wcyc,
                        "true_cycle_pct": round(100.0 * wcyc / tot_true, 2) if tot_true else 0.0,
                        "avg_cores": round(sum(clist) / len(clist), 1),
                    }
                )

    return {
        "pass_summaries": pass_summaries,
        "core_histograms": core_histograms,
        "op_breakdowns": op_breakdowns,
        "attributions": attributions,
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def collect_all_runs(extra_runs_root: Path | None = None) -> list[tuple[str, Path]]:
    runs: list[tuple[str, Path]] = []
    if DEFAULT_BASELINE_RUN.is_dir():
        runs.append(("train_32x32_opt0_baseline", DEFAULT_BASELINE_RUN))
    root = extra_runs_root or (WORKSPACE / "output/investigation/resnet18_runs")
    if root.is_dir():
        for mf in sorted(root.glob("single/*/manifest.json")):
            meta = json.loads(mf.read_text())
            if meta.get("status") == "completed" and meta.get("experiment") == "resnet18":
                mode = "train" if meta.get("backward", "native") != "none" else "infer"
                sz = meta.get("size", 32)
                opt = meta.get("optimizations", {}).get("optimization_level", 0)
                name = meta.get("name") or f"{mode}_{sz}x{sz}_opt{opt}"
                runs.append((name, mf.parent))
    return runs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs-root", type=Path, default=WORKSPACE / "output/investigation/resnet18_runs"
    )
    parser.add_argument("--out", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    runs = collect_all_runs(args.runs_root)
    all_pass, all_hist, all_ops, all_attr = [], [], [], []
    for label, rdir in runs:
        print(f"Analyzing {label} ({rdir})...")
        res = analyze_run(rdir, label=label)
        all_pass.extend(res["pass_summaries"])
        all_hist.extend(res["core_histograms"])
        all_ops.extend(res["op_breakdowns"])
        all_attr.extend(res["attributions"])

    write_csv(args.out / "measured_runs.csv", all_pass)
    write_csv(args.out / "core_histograms.csv", all_hist)
    write_csv(args.out / "operation_breakdowns.csv", all_ops)
    write_csv(args.out / "root_cause_attribution.csv", all_attr)
    (args.out / "measured_stats.json").write_text(
        json.dumps(
            {
                "pass_summaries": all_pass,
                "core_histograms": all_hist,
                "op_breakdowns": all_ops,
                "attributions": all_attr,
            },
            indent=2,
        )
    )
    print(f"Saved trace stats for {len(runs)} run(s) to {args.out}")


if __name__ == "__main__":
    main()
