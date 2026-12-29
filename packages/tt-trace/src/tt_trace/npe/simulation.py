"""Run one bounded offline analysis at a time, with reusable, immutable inputs."""

import fcntl
import json
import re
import subprocess
import sys
import time
from collections import defaultdict
from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from tt_topology import Topology

from ..artifacts import load, run_id, save
from ..compact import traffic_index
from ..noc import Traffic, dispatch_key
from ..traces import separate_mock_dispatches
from . import CACHE, MODEL_HASH, PREFIX, RESOLUTIONS, REVISION, ROUTING_PATCH, check, environment
from .timeline import commands, reconcile

TIMELINE = "timeline.json.zst"


def _simulate(folder, cycles, cancelled):
    # Isolate native failures and bound the estimator's per-timestep allocations.
    command = [
        "prlimit",
        "--as=4294967296",
        "--core=0",
        "--",
        sys.executable,
        "-I",
        Path(__file__).with_name("worker.py"),
        PREFIX / "lib",
        str(cycles),
    ]
    with (folder / "log").open("w+", errors="replace") as log:
        with subprocess.Popen(
            command, cwd=folder, env=environment(PREFIX), stdout=log, stderr=subprocess.STDOUT
        ) as proc:
            deadline = time.monotonic() + 120
            try:
                while proc.poll() is None:
                    if cancelled():
                        raise KeyboardInterrupt
                    if time.monotonic() >= deadline:
                        raise RuntimeError("TT-NPE exceeded 120 seconds for this dispatch")
                    try:
                        proc.wait(timeout=0.2)
                    except subprocess.TimeoutExpired:
                        continue
            finally:
                if proc.poll() is None:
                    proc.kill()
        if proc.returncode or not (folder / "native.json").is_file():
            log.seek(0)
            message = re.sub(r"\x1b\[[0-9;]*m", "", log.read()).strip()
            raise RuntimeError(f"TT-NPE failed (exit {proc.returncode}): {message[-700:]}")


def _digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _cached(folder, inputs):
    try:
        result = load(folder / "manifest.json")
        summary = result["summary"]
        if (
            result["inputs"] == inputs
            and isinstance(summary, dict)
            and summary["matched_routes"] == summary["transfers"] > 0
            and summary["payload_bytes"] > 0
            and 0 <= summary["first_cycle"] < summary["end_cycle"]
            and summary["trace_origin_tick"] >= 0
            and summary["timesteps"] > 0
            and result["sha256"] == _digest(folder / TIMELINE)
        ):
            return summary
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def _recorded(rows):
    """Dispatches without commands have no simulated demand. Preserve their recorded clock."""
    group = Traffic()
    cb_ticks = []
    for row in rows:
        if row.get("cb_event"):
            cb_ticks.append(row["timestamp"])
        else:
            group.record_kernel(row)
    group.finish()
    if not group.ticks and (group.starts or group.ends or not cb_ticks):
        raise ValueError("No payload and no complete kernel timing")
    ticks = cb_ticks.copy()
    if group.ticks:
        ticks.extend((min(group.starts.values()), max(group.ends.values())))
    return {
        "recorded_only": "cb" if cb_ticks else "kernel",
        "trace_origin_tick": min(ticks),
        "end_cycle": max(ticks) - min(ticks),
    }


def _dispatch(cache, chip, descriptor, rows, cycles, simulate, cancelled):
    if not rows:
        raise ValueError("No matching NoC records")
    if not any(
        row.get("type") or "fabric_send" in row or row.get("dst_device_id", 0) for row in rows
    ):
        return _recorded(rows)
    rows = [row for row in rows if not row.get("cb_event")]
    raw = json.dumps(rows, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()
    inputs = {
        "version": 2,
        "tt_npe": REVISION,
        "model_sha256": MODEL_HASH,
        "congestion": "fast",
        "cycles_per_timestep": cycles,
        "soc_sha256": sha256(descriptor).hexdigest(),
        "trace_sha256": sha256(raw).hexdigest(),
    }
    # Previous successful timelines already passed exact link-set equality.
    # Reuse them with their original provenance; rejected routes were never cached.
    for identity in (dict(inputs, routing_patch=ROUTING_PATCH), inputs):
        key = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        folder = cache / key
        if summary := _cached(folder, identity):
            return dict(summary, timeline=str(folder / TIMELINE), cached=True)
    inputs["routing_patch"] = ROUTING_PATCH
    key = sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    folder = cache / key
    path = folder / TIMELINE
    if not simulate:
        raise ValueError("No matching validated timeline in cache")
    # Both Metal pins exclude QUICK-SEND in the host exporter but emit
    # QUICK-PUSH in firmware. The profiler's own flush may lack its end
    # marker. Keep the original cache identity and every command and kernel tick.
    clean = [
        row
        for row in rows
        if row.get("type")
        or row.get("zone") not in ("PROFILER-NOC-QUICK-PUSH", "PROFILER-NOC-QUICK-SEND")
    ]
    ignored = len(rows) - len(clean)
    if ignored:
        rows = clean
        raw = json.dumps(rows, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()
    items = commands(rows, chip)
    start = min(row["timestamp"] for row in rows)
    if not any(row.get("zone_phase") == "ZONE_START" for row in rows):
        raise ValueError("Missing TT-Metal zone markers")
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("This dispatch is already being simulated") from None
        if summary := _cached(folder, inputs):
            return dict(summary, timeline=str(path), cached=True)
        with TemporaryDirectory(dir=folder) as stage:
            tmp = Path(stage)
            (tmp / "trace.json").write_bytes(raw)
            (tmp / "soc_descriptor.yaml").write_bytes(descriptor)
            before = time.monotonic()
            _simulate(tmp, cycles, cancelled)
            timeline = load(tmp / "native.json")
            summary = reconcile(timeline, chip, items, cycles)
            # The native summary includes rates over a synthetic accounting window.
            # Keep the transfer and timestep observations only.
            payload = json.dumps(
                {
                    "transfers": timeline["noc_transfers"],
                    "frames": timeline["timestep_data"],
                },
                separators=(",", ":"),
                allow_nan=False,
            ).encode()
            with (tmp / TIMELINE).open("wb") as stream:
                if subprocess.run(
                    ["zstd", "-qc"], input=payload, stdout=stream, check=False
                ).returncode:
                    raise RuntimeError("TT-NPE timeline compression failed")
            summary.update(
                routing_patch=ROUTING_PATCH,
                ignored_profiler_markers=ignored,
                trace_origin_tick=start,
                elapsed_s=time.monotonic() - before,
                compressed_bytes=(tmp / TIMELINE).stat().st_size,
            )
            if cancelled():
                raise KeyboardInterrupt
            (tmp / TIMELINE).replace(path)
            save(
                folder / "manifest.json",
                {
                    "inputs": inputs,
                    "sha256": _digest(path),
                    "summary": summary,
                },
            )
            return dict(summary, timeline=str(path), cached=False)


def analyse(
    run,
    *,
    step=None,
    dispatch=None,
    event_ids=None,
    cycles=32,
    simulate=False,
    cache=CACHE,
    progress=lambda message: None,
    cancelled=lambda: False,
):
    """Report cached results, optionally simulating missing dispatches. Never write to a run."""
    if cycles not in RESOLUTIONS:
        raise ValueError(f"Choose a simulation resolution in {RESOLUTIONS}")
    meta = load(run / "manifest.json")
    if meta.get("backend") != "ttsim":
        raise ValueError("TT-NPE requires a TT-Sim capture with detailed NoC records")
    descriptor_path = run / "inputs/soc_descriptor.yaml"
    if not descriptor_path.is_file():
        raise ValueError("This capture has no saved SoC descriptor")
    descriptor = descriptor_path.read_bytes()
    try:
        chip = Topology(yaml.safe_load(descriptor), captured=True)
    except (yaml.YAMLError, AttributeError, KeyError, TypeError) as exc:
        raise ValueError("Invalid captured SoC descriptor") from exc
    if chip.arch != "Blackhole":
        raise ValueError("Only Blackhole is supported")
    events = load(run / "reports/events.json")
    separate_mock_dispatches(run, meta, events, [])
    selected = [
        e
        for e in events
        if e.get("dispatch_id") is not None
        and (event_ids is None or e["id"] in event_ids)
        and (step is None or e["step"] == step)
        and (dispatch is None or e["dispatch_id"] == dispatch)
    ]
    if not selected:
        raise ValueError("No device dispatches match this selection")
    if simulate:
        check()
    results = []
    with traffic_index(run) as (names, read):
        files = defaultdict(list)
        for name in names:
            files[dispatch_key(name)].append(name)
        for i, event in enumerate(selected, 1):
            if cancelled():
                raise KeyboardInterrupt
            key = event["device"], event["dispatch_id"]
            result = {
                k: event.get(k) for k in ("step", "phase", "device", "dispatch_id", "operation")
            }
            result["event_id"] = event["id"]
            progress(f"{i}/{len(selected)} · dispatch {key[1]}")
            try:
                if key[0] != 0:
                    raise ValueError("Only single-chip device 0 is supported")
                rows = [
                    row
                    for name in files[key]
                    for row in read(name)
                    if (row.get("src_device_id"), row.get("run_host_id")) == key
                ]
                result.update(_dispatch(cache, chip, descriptor, rows, cycles, simulate, cancelled))
            except (
                OSError,
                ValueError,
                RuntimeError,
                KeyError,
                TypeError,
                IndexError,
                AttributeError,
            ) as exc:
                result["error"] = str(exc)
            results.append(result)
    count = sum("timeline" in r for r in results)
    return {
        "run_id": run_id(run),
        "revision": REVISION,
        "cycles_per_timestep": cycles,
        "completed": count,
        "recorded_only": sum("recorded_only" in r for r in results),
        "selected": len(selected),
        "cached": sum(bool(r.get("cached")) for r in results),
        "validated_transfers": sum(r.get("transfers", 0) for r in results),
        "validated_bytes": sum(r.get("payload_bytes", 0) for r in results),
        "dispatches": results,
    }
