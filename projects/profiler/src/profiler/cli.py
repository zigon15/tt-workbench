"""Questionary menu and noninteractive command line for the same experiment runner."""

import argparse
import importlib.util
import json
import math
import signal
import subprocess
import sys
import threading
from pathlib import Path

import questionary

from tt_experiments import BENCHMARKS, MODELS
from tt_trace.artifacts import (
    DEFAULT_RUNS,
    load,
    resolve_run,
    resolve_suite,
    run_files,
    run_id,
    save,
)

from .compare import compare, comparison_table
from .config import CHOICES, catalog, preset, resolve
from .optimizations import OPTIONS
from .provenance import build_lock, preview
from .report import report
from .runner import ROOT
from .suite import resolve_suite_config, run_job, smoke_test

HAS_VIEWER = importlib.util.find_spec("tt_explorer") is not None

BUILDS = {
    "packages": ["uv", "build", "--all-packages", "--out-dir", "output/dist"],
    "viewer": ["bash", "scripts/build_viewer.sh"],
    "simulator": [sys.executable, "scripts/build_ttsim.py"],
    "tracy": ["bash", "scripts/build_tracy.sh"],
    "wheel": [sys.executable, "scripts/setup_wheel.py"],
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
    cli.add_argument(
        "-i", "--interactive", action="store_true", help="prompt for missing selections"
    )
    cli.add_argument("--allow-dirty", action="store_true", help="accept uncommitted changes once")
    subs = cli.add_subparsers(dest="command")
    options = subs.add_parser(
        "options", help="describe profile controls and installed TT options as JSON"
    )
    options.add_argument("--tt-python", type=Path)
    build = subs.add_parser("build", help="prepare a simulator, tools or compiler environment")
    build.add_argument("target", choices=BUILDS, nargs="?")
    smoke = subs.add_parser("smoke", help="run a TT-XLA addition using the simulator")
    smoke.add_argument("--tt-python", type=Path)
    smoke.add_argument("--allow-dirty", action="store_true", default=argparse.SUPPRESS)
    smoke.add_argument("--output", type=Path, default=argparse.SUPPRESS)
    run = argparse.ArgumentParser(add_help=False)
    run.add_argument(
        "--config", type=Path, help="read a version 1 profile preset (flags override fields)"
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
        choices=["native", "matmul"],
        help="capture gradients (default: native); resnet18 uses a batch of two",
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
    run.add_argument(
        "--tt-python", type=Path, help="Python interpreter with the Tenstorrent PJRT plugin"
    )
    run.add_argument("--timeout", type=positive, help="worker time limit in seconds")
    suite = subs.add_parser("suite", parents=[run], help="profile a selection of models")
    suite.add_argument("--models", nargs="+", choices=BENCHMARKS)
    suite.add_argument("--workers", help="concurrent captures (auto or a positive integer)")
    suite.add_argument("--fail-fast", action=argparse.BooleanOptionalAction, default=None)
    suite.add_argument("--retry", help="retry unfinished or failed models from a suite")
    suite.add_argument("--baseline", help="suite ID for comparison in Explorer")
    suite.add_argument("--control-stdin", action="store_true", help=argparse.SUPPRESS)
    run = subs.add_parser("run", parents=[run], help="capture a training or inference experiment")
    run.add_argument("experiment", choices=MODELS, nargs="?")
    run.add_argument("--reference", help="reuse a CPU run's fixture, seed and shape")
    diff = subs.add_parser("compare", help="compare tensors from two runs")
    diff.add_argument("reference", nargs="?")
    diff.add_argument("candidate", nargs="?")
    replay = subs.add_parser("replay", help="rebuild reports offline from a run ID or path")
    replay.add_argument("run_id", nargs="?")
    commands = [run, suite, diff, replay, build, options]
    if HAS_VIEWER:
        from tt_explorer.command import add_arguments

        view = subs.add_parser("visualize", help="open the native PySide6 trace explorer")
        add_arguments(view)
        commands.append(view)
    for sub in commands:
        sub.add_argument("--output", type=Path, default=argparse.SUPPRESS)
        sub.add_argument(
            "-i",
            "--interactive",
            action="store_true",
            default=argparse.SUPPRESS,
            help="prompt for missing selections",
        )
    return cli


def choose(label, choices):
    if not choices:
        raise ValueError(f"No choices available for {label}")
    answer = questionary.select(label, choices=choices).ask()
    if answer is None:
        raise KeyboardInterrupt
    return answer


def saved_run(output, value, label, interactive):
    if not value and interactive:
        choices = []
        for path in sorted(run_files(output), reverse=True):
            meta = load(path)
            title = f"{meta['experiment']} · {run_id(path.parent)} · {meta['status']}"
            choices.append(questionary.Choice(title, value=str(path.parent)))
        value = choose(label, choices)
    if not value:
        raise ValueError(f"Missing {label.lower()}: provide a run ID or path")
    return resolve_run(output, value)


def terminal(event, **data):
    if event in ("suite", "suite_report"):
        print(f"Suite: {data['path']} {data.get('status', '')}", flush=True)
    elif event == "model":
        print(f"{data['model']}: {data['status']}", flush=True)
    elif event == "progress" and "phase" not in data:
        print(data["message"], flush=True)
    elif event == "run":
        print(f"Run: {data['path']}", flush=True)
    elif event == "error":
        print(data["message"], file=sys.stderr)
    elif event == "report":
        print(f"Report: {data['path']}")
        print(f"Events: {data['events']} {data['attribution']}")
        print("CPU comparison:", "pass" if data["numeric_pass"] else "failed")


def prompts(args):
    args.backend = args.backend or choose("Backend", CHOICES["backend"])
    if not args.reference and args.backend == "ttsim":
        choices = []
        for path in sorted(run_files(args.output), reverse=True):
            meta = load(path)
            if (
                meta["backend"] == "cpu"
                and meta["status"] == "completed"
                and args.experiment in (None, meta["experiment"])
            ):
                choices.append(
                    questionary.Choice(
                        f"{meta['experiment']} · {run_id(path.parent)}", value=str(path.parent)
                    )
                )
        if choices and args.seed is None and args.size is None:
            selected = choose("Reference inputs", ["Generate new", *choices])
            if selected != "Generate new":
                args.reference = selected
    reference = resolve_run(args.output, args.reference) if args.reference else None
    if reference:
        meta = load(reference / "manifest.json")
        args.experiment = args.experiment or meta["experiment"]
        if meta.get("backward") == "none" and args.backward is None:
            args.backward = "none"
    if not args.experiment:
        args.experiment = choose("Experiment", list(MODELS))
    model = MODELS[args.experiment]
    if not reference:
        label = "Features" if getattr(model, "vector", False) else "Spatial size"
        args.size = args.size or int(choose(label, [str(s) for s in model.sizes]))
    dtypes = CHOICES["precision"]
    args.precision = args.precision or choose(
        "Precision", dtypes if args.backend == "cpu" else dtypes[::-1]
    )
    if args.backward is None:
        paths = [p for p in model.backward_paths if not reference or p != "none"]
        args.backward = paths[0] if len(paths) == 1 else choose("Backward", paths)
    if args.backend == "ttsim":
        args.tt_mode = args.tt_mode or choose("TT-XLA path", CHOICES["tt_mode"])
        if args.noc is None:
            args.noc = choose("NoC transfer capture", ["Off", "On"]) == "On"
        if (
            args.fp32_acc is None
            and choose("Destination accumulation", ["compiler default", "fp32"]) == "fp32"
        ):
            args.fp32_acc = True


def suite_request(args, config):
    if sum(map(bool, (args.models, args.retry, args.config))) != 1:
        raise ValueError("Specify one of --models, --config or --retry")
    if args.retry:
        path = resolve_suite(args.output, args.retry)
        config = load(path / "configuration.json")
        jobs = load(path / "suite.json")["models"]
        config["profiles"] = [
            p for p in config["profiles"] if jobs[p["experiment"]]["status"] != "passed"
        ]
        config["retry_of"] = path.name
    if args.models:
        config = {"version": 1, "profiles": [{"version": 1, "experiment": m} for m in args.models]}
    if not isinstance(config, dict) or not isinstance(config.get("profiles"), list):
        raise TypeError("Expected a suite with profiles")
    overrides = {
        k: v
        for k, v in vars(args).items()
        if v is not None
        and k
        in {
            "size",
            "steps",
            "seed",
            "warmup",
            "precision",
            "backend",
            "backward",
            "tt_mode",
            "tt_python",
            "noc",
            "profiler_program_support_count",
            "timeout",
            "atol",
            "rtol",
            "relative_l2",
            *OPTIONS,
        }
    }
    if "tt_python" in overrides:
        overrides["tt_python"] = str(overrides["tt_python"])
    for profile in config["profiles"]:
        preset(profile)
        profile.update(overrides)
    for key in ("name", "description", "workers", "fail_fast", "baseline"):
        value = getattr(args, key)
        if value is not None:
            config[key] = int(value) if key == "workers" and value != "auto" else value
    return config


def run_experiment(args):
    config = None
    if args.config:
        if str(args.config) != "-":
            config = load(args.config)
        elif getattr(args, "control_stdin", False):
            config = json.loads(sys.stdin.readline())
        else:
            config = json.load(sys.stdin)
    suite = None
    if args.command == "suite":
        suite = suite_request(args, config)
        profiles = resolve_suite_config(args.output, suite)
    else:
        if args.config:
            for key, value in preset(config).items():
                if getattr(args, key) is None:
                    setattr(args, key, value)
        if args.interactive:
            prompts(args)
        if args.warmup is not None and args.warmup < 0:
            raise ValueError("Warm-up steps must be nonnegative")
        profiles = [resolve(args.output, vars(args))]

    lock = threading.Lock()

    def emit(event, **data):
        with lock:
            if args.json:
                print(json.dumps({"event": event, **data}), flush=True)
            else:
                terminal(event, **data)

    cancelled = set()

    def cancel(*_):
        cancelled.add(None)

    def controls():
        for line in sys.stdin:
            cancelled.add(line.strip())

    if suite and args.control_stdin:
        threading.Thread(target=controls, daemon=True).start()
    previous = {s: signal.signal(s, cancel) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        return run_job(
            args.output,
            profiles,
            emit,
            lambda name=None: name in cancelled,
            suite=suite,
            allow_dirty=args.allow_dirty,
        )
    finally:
        for s, handler in previous.items():
            signal.signal(s, handler)


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    try:
        if args.command is None:
            if not sys.stdin.isatty() and not args.interactive:
                cli.print_help()
                return 2
            actions = ["run", "compare", "replay", "build", "smoke"]
            if HAS_VIEWER:
                actions.insert(1, "visualize")
            command = choose("Action", actions)
            consent = ["--allow-dirty"] if args.allow_dirty else []
            args = cli.parse_args(
                ["--output", str(args.output), "--interactive", *consent, command]
            )
        if args.command == "options":
            print(json.dumps({**catalog(args.tt_python), "source": preview(args.output)}))
            return 0
        if args.command == "build":
            target = args.target
            if not target and (args.interactive or sys.stdin.isatty()):
                target = choose("Build target", list(BUILDS))
            if not target:
                raise ValueError("Provide a build target or use -i")
            with build_lock(target in ("stack", "llvm", "simulator", "tracy", "wheel")):
                return subprocess.run(BUILDS[target], cwd=ROOT, check=False).returncode
        if args.command == "smoke":
            return smoke_test(args.output, args.tt_python, args.allow_dirty, terminal)
        if args.command in ("run", "suite"):
            return run_experiment(args)
        if args.command == "visualize":
            from tt_explorer.command import open_run

            if args.interactive and not args.run_id:
                args.run_id = saved_run(args.output, None, "Run", True)
            return open_run(args)
        if args.command == "compare":
            reference = saved_run(args.output, args.reference, "Reference", args.interactive)
            candidate = saved_run(args.output, args.candidate, "Candidate", args.interactive)
            result = compare(candidate, reference)
            print(comparison_table(result))
            save(candidate / "reports" / f"against-{run_id(reference)}.json", result)
            return 0 if result["pass"] else 2
        run = saved_run(args.output, args.run_id, "Run", args.interactive)
        print(report(run))
        print(run / "reports/summary.md")
        return 0
    except KeyboardInterrupt:
        return 130
    except (ValueError, OSError, KeyError, RuntimeError, ImportError, TypeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
