"""Offline spatial memory coverage, separate from aggregated Tracy buffer lifetimes."""

import json

from tt_memory import read_locations
from tt_memory.occupancy import Occupancy
from tt_trace.artifacts import load, run_id
from tt_trace.noc import residency_coverage, topology_for_run
from tt_trace.traces import separate_mock_dispatches


def report(run, args):
    meta = load(run / "manifest.json")
    chip = topology_for_run(run)
    if meta["backend"] != "ttsim" or not chip or not chip.captured:
        raise ValueError("Memory occupancy requires a TT-Sim capture with a saved SoC descriptor")
    events = load(run / "reports/events.json")
    separate_mock_dispatches(run, meta, events, [])
    events = [
        e
        for e in events
        if e.get("dispatch_id") is not None
        and (args.dispatch is None or e["dispatch_id"] == args.dispatch)
        and (args.step is None or e["step"] == args.step)
    ]
    coverage = dict(residency_coverage(run, events, chip)) if args.events else {}
    mocks = meta.get("mock_meshes", [])
    pools, cores, channels = read_locations(run / "traces/allocations.csv", mocks)
    index = Occupancy(run / "traces/metal/memory.jsonl", chip, mocks, cores, channels)
    count = known = 0
    if args.json:
        print('{"run_id":' + json.dumps(run_id(run)) + ',"dispatches":[')
    else:
        print(f"{run_id(run)} · tracked bytes per dispatch · peak L1 and DRAM are per bank")
    for event in events:
        dispatch = event["dispatch_id"]
        counts = coverage.get(event["id"])
        sample = index.sample(event)
        live = {name: pool.live(event.get("tracy_ns")) for name, pool in pools.items()}
        known += int(sample.located)
        if args.json:
            row = {
                "step": event["step"],
                "dispatch_id": dispatch,
                "source": sample.source,
                "live_by_pool": live,
                "occupancy": list(sample.export(event, chip)),
            }
            if args.events:
                row["events"] = counts
            print(("," if count else "") + json.dumps(row, allow_nan=False))
        else:
            label = f"Step {event['step']} #{dispatch}"
            if sample.located:
                core = max((v.used for v in sample.cores.values()), default="—")
                dram = max((v.used for v in sample.channels.values()), default="—")
                cb = max(
                    (v.circular for v in sample.cores.values() if v.circular is not None),
                    default="—",
                )
                dfb = max(
                    (v.dataflow for v in sample.cores.values() if v.dataflow is not None),
                    default="—",
                )
                print(
                    f"{label}: {len(sample.cores)} cores · peak L1 {core} · CB {cb} · DFB/scratch {dfb}"
                    f" · {len(sample.channels)} channels · peak DRAM {dram} · {sample.source}"
                )
            else:
                totals = ", ".join(f"{k}: {v}" for k, v in live.items() if v is not None)
                print(
                    f"{label}: {sample.warning or 'No bank placement'} · {totals or 'no Tracy totals'}"
                )
            if args.events:
                print(
                    f"  addresses {counts['addressed']}/{counts['transfers']} · "
                    f"reserve {counts['reserve']} · push {counts['push']} · pop {counts['pop']} · "
                    f"compute push/pop {counts['compute_push']}/{counts['compute_pop']}"
                    if counts
                    else "  No matching NoC records"
                )
        count += 1
    if args.json:
        print(f'],"located":{known},"selected":{count},"rejected":{index.rejected}}}')
    else:
        print(f"{known}/{count} dispatches with placement · {index.rejected} rejected records")
    return 0 if known == count and count and not index.rejected else 2
