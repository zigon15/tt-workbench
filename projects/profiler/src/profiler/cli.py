"""Command-line interface to TT Workbench captures and reports."""

import argparse
import importlib.util
import json
import math
import signal
import subprocess
import sys
import threading
from dataclasses import asdict
from pathlib import Path

from tt_experiments import MODELS, benchmark_names
from tt_trace.artifacts import (
    DEFAULT_RUNS,
    WORKSPACE,
    load,
    resolve_run,
    resolve_suite,
    run_id,
    save,
    saved_profile,
    suite_profile,
)

from .api import PROFILE_KEYS, Cancellation, catalog, run_profile
from .build import build_lock
from .config import CHOICES, preset
from .optimizations import OPTIONS

HAS_VIEWER = importlib.util.find_spec("tt_explorer") is not None

BUILDS = {
    "packages": ["uv", "build", "--all-packages", "--out-dir", "output/dist"],
    "viewer": ["bash", "scripts/build_viewer.sh"],
    "simulator": [sys.executable, "scripts/build_ttsim.py"],
    "tracy": ["bash", "scripts/build_tracy.sh"],
    "llvm": ["bash", "scripts/stack.sh", "llvm"],
    "stack": ["bash", "scripts/stack.sh", "build"],
}


def positive(value):
    if int(value) < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return int(value)


def tolerance(value):
    if not math.isfinite(float(value)) or float(value) < 0:
        raise argparse.ArgumentTypeError("must be a finite nonnegative value")
    return float(value)


def parser():
    cli = argparse.ArgumentParser(prog="tt-profile", description=__doc__)
    cli.add_argument(
        "--output", type=Path, default=DEFAULT_RUNS, help="run store (default: %(default)s)"
    )
    cli.add_argument("--allow-dirty", action="store_true", help="accept uncommitted changes once")
    subs = cli.add_subparsers(dest="command")
    options = subs.add_parser("options", help="describe available profile settings as JSON")
    build = subs.add_parser("build", help="prepare a simulator, tools or compiler environment")
    build.add_argument("target", choices=BUILDS)
    smoke = subs.add_parser("smoke", help="run a TT-XLA addition using the simulator")
    smoke.add_argument("--allow-dirty", action="store_true", default=argparse.SUPPRESS)
    smoke.add_argument("--output", type=Path, default=argparse.SUPPRESS)
    run = argparse.ArgumentParser(add_help=False)
    run.add_argument(
        "--config", type=Path, help="read a preset or run manifest (flags override fields)"
    )
    run.add_argument("--name", help="display name for this capture")
    run.add_argument("--description", help="purpose of the experiment")
    run.add_argument(
        "--allow-dirty",
        action="store_true",
        default=argparse.SUPPRESS,
        help="record and accept local changes once",
    )
    run.add_argument(
        "--warmup", type=int, help="additional initial steps excluded from benchmark statistics"
    )
    run.add_argument("--json", action="store_true", help="stream newline-delimited JSON events")
    run.add_argument("--backend", choices=CHOICES["backend"])
    run.add_argument(
        "--noc",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="instrument TT-Metal kernels to record NoC transfers and cores",
    )
    run.add_argument(
        "--size", type=int, choices=sorted({s for m in MODELS.values() for s in m.sizes})
    )
    run.add_argument("--seed", type=int)
    run.add_argument("--steps", type=positive)
    run.add_argument("--precision", choices=CHOICES["precision"])
    mode = run.add_mutually_exclusive_group()
    mode.add_argument(
        "--backward",
        choices=[p for p in CHOICES["backward"] if p != "none"],
        help="capture gradients (default: model's first supported path)",
    )
    mode.add_argument(
        "--forward-only",
        dest="backward",
        action="store_const",
        const="none",
        help="capture inference in eval mode without gradients",
    )
    run.add_argument(
        "--tt-mode",
        choices=CHOICES["tt_mode"],
        help="tagged TT-XLA legacy path or unmodified default executor",
    )
    run.add_argument(
        "--profiler-program-support-count", type=positive, help="NoC buffer program count"
    )
    for name, option in OPTIONS.items():
        flag = "--" + name.replace("_", "-")
        prefix = "Experimental. " if option.experimental else ""
        details = (option.help, option.tradeoff, option.recommendation)
        hint = prefix + " ".join(filter(None, details))
        if type(option.choices[0]) is bool:
            run.add_argument(flag, action=argparse.BooleanOptionalAction, help=hint)
        else:
            run.add_argument(flag, type=type(option.choices[0]), choices=option.choices, help=hint)
    for flag in ("atol", "rtol", "relative-l2"):
        run.add_argument(f"--{flag}", type=tolerance, help="override the limit before running")
    run.add_argument("--timeout", type=positive, help="worker time limit in seconds")
    suite = subs.add_parser("suite", parents=[run], help="profile a selection of models")
    suite.add_argument("--models", nargs="+", choices=benchmark_names())
    suite.add_argument("--workers", help="concurrent captures (auto or a positive integer)")
    suite.add_argument("--fail-fast", action=argparse.BooleanOptionalAction, default=None)
    suite.add_argument("--retry", help="retry unfinished or failed models from a suite")
    suite.add_argument("--baseline", help="suite ID for comparison in Explorer")
    run = subs.add_parser("run", parents=[run], help="capture a training or inference experiment")
    run.add_argument("experiment", choices=MODELS, nargs="?")
    run.add_argument("--reference", help="reuse a CPU run's fixture, seed and shape")
    diff = subs.add_parser("compare", help="compare tensors from two runs")
    diff.add_argument("reference")
    diff.add_argument("candidate")
    replay = subs.add_parser("replay", help="rebuild reports offline from a run ID or path")
    replay.add_argument("run_id")
    commands = [run, suite, diff, replay, build, options]
    if HAS_VIEWER:
        from tt_explorer.command import add_arguments

        view = subs.add_parser("visualize", help="open the native PySide6 trace explorer")
        add_arguments(view)
        commands.append(view)
    for sub in commands:
        sub.add_argument("--output", type=Path, default=argparse.SUPPRESS)
    return cli


def terminal(update):
    match update.event:
        case "suite" | "suite_report":
            print(f"Suite: {update.path} {getattr(update, 'status', '')}", flush=True)
        case "model":
            print(f"{update.model}: {update.status}", flush=True)
        case "progress" if not update.phase:
            print(update.message, flush=True)
        case "run":
            print(f"Run: {update.path}", flush=True)
        case "error":
            print(update.message, file=sys.stderr)
        case "report":
            print(f"Report: {update.path}")
            print(f"Events: {update.events} {update.attribution}")
            print("CPU comparison:", "pass" if update.numeric_pass else "failed")


def request_from_args(args):
    values = {k: v for k, v in vars(args).items() if k in PROFILE_KEYS and v is not None}
    data = {"version": 1}
    if args.config:
        data = json.load(sys.stdin) if str(args.config) == "-" else load(args.config)
    if args.command == "run":
        if isinstance(data, dict) and "format" in data and "run_id" in data:
            data = saved_profile(data)
        return {"version": 1, **preset(data), **values}
    if sum(map(bool, (args.models, args.retry, args.config))) != 1:
        raise ValueError("Specify one of --models, --config or --retry")
    if args.retry:
        data = suite_profile(resolve_suite(args.output, args.retry), retry=True)
    elif args.models:
        data["profiles"] = [{"version": 1, "experiment": m} for m in args.models]
    if not isinstance(data, dict) or not isinstance(data.get("profiles"), list):
        raise TypeError("Expected a suite with profiles")
    for key in ("name", "description", "workers", "fail_fast", "baseline"):
        value = getattr(args, key)
        values.pop(key, None)
        if value is not None:
            data[key] = int(value) if key == "workers" and value != "auto" else value
    data["profiles"] = [{"version": 1, **preset(p), **values} for p in data["profiles"]]
    return data


def run_experiment(args):
    request = request_from_args(args)
    lock = threading.Lock()
    cancelled = Cancellation()

    def emit(update):
        with lock:
            if args.json:
                data = {k: v for k, v in asdict(update).items() if v is not None}
                print(json.dumps({"event": update.event, **data}, default=str), flush=True)
            else:
                terminal(update)

    previous = {
        s: signal.signal(s, lambda *_: cancelled.cancel()) for s in (signal.SIGINT, signal.SIGTERM)
    }
    try:
        return run_profile(
            request,
            output=args.output,
            on_progress=emit,
            cancelled=cancelled,
            allow_dirty=args.allow_dirty,
        ).code
    finally:
        for s, handler in previous.items():
            signal.signal(s, handler)


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    try:
        if args.command is None:
            cli.print_help()
            return 0
        if args.command == "options":
            print(json.dumps(catalog()))
            return 0
        if args.command == "build":
            target = args.target
            with build_lock(target in ("stack", "llvm", "simulator", "tracy")):
                return subprocess.run(BUILDS[target], cwd=WORKSPACE, check=False).returncode
        if args.command == "smoke":
            from .build import smoke_test

            return smoke_test(args.output, args.allow_dirty, terminal)
        if args.command in ("run", "suite"):
            return run_experiment(args)
        if args.command == "visualize":
            from tt_explorer.command import open_run

            return open_run(args)
        if args.command == "compare":
            from .compare import compare, comparison_table

            reference = resolve_run(args.output, args.reference)
            candidate = resolve_run(args.output, args.candidate)
            result = compare(candidate, reference)
            print(comparison_table(result))
            save(candidate / "reports" / f"against-{run_id(reference)}.json", result)
            return 0 if result["pass"] else 2
        from .report import report

        run = resolve_run(args.output, args.run_id)
        print(report(run))
        print(run / "reports/summary.md")
        return 0
    except KeyboardInterrupt:
        return 130
    except (ValueError, OSError, KeyError, RuntimeError, ImportError, TypeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
