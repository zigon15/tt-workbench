"""Questionary menu and noninteractive command line for the same experiment runner."""

import argparse
import importlib.util
import math
import os
import subprocess
import sys
from pathlib import Path

import questionary

from tt_experiments import MODELS
from tt_trace.artifacts import DEFAULT_RUNS, TOOLCHAINS, load, resolve_run, save

from .compare import compare, comparison_table
from .report import failure, report
from .runner import ROOT, execute, prepare, simulator_env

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
    subs = cli.add_subparsers(dest="command")
    build = subs.add_parser("build", help="prepare a simulator, tools or compiler environment")
    build.add_argument("target", choices=BUILDS, nargs="?")
    smoke = subs.add_parser("smoke", help="run a TT-XLA addition using the simulator")
    smoke.add_argument("--tt-python", type=Path)
    smoke.add_argument("--output", type=Path, default=argparse.SUPPRESS)
    run = subs.add_parser("run", help="capture a training or inference experiment")
    run.add_argument("experiment", choices=MODELS, nargs="?")
    run.add_argument("--backend", choices=["cpu", "ttsim"])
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
    run.add_argument("--steps", type=positive, default=2)
    run.add_argument("--precision", choices=["float32", "bfloat16"])
    mode = run.add_mutually_exclusive_group()
    mode.add_argument("--backward", choices=["native", "matmul"])
    mode.add_argument(
        "--forward-only",
        dest="backward",
        action="store_const",
        const="none",
        help="capture inference in eval mode without gradients (default for resnet18)",
    )
    run.add_argument(
        "--tt-mode",
        choices=["metadata", "default"],
        help="tagged TT-XLA legacy path or unmodified default executor",
    )
    run.add_argument(
        "--fp32-acc", action="store_true", help="request TT FP32 destination accumulation"
    )
    for flag in ("atol", "rtol", "relative-l2"):
        run.add_argument(f"--{flag}", type=tolerance, help="override the limit before running")
    run.add_argument(
        "--tt-python", type=Path, help="Python interpreter with the Tenstorrent PJRT plugin"
    )
    run.add_argument("--timeout", type=positive, default=600, help="worker time limit in seconds")
    run.add_argument("--reference", help="reuse a CPU run's fixture, seed and shape")
    diff = subs.add_parser("compare", help="compare tensors from two runs")
    diff.add_argument("reference", nargs="?")
    diff.add_argument("candidate", nargs="?")
    replay = subs.add_parser("replay", help="rebuild reports offline from a run ID or path")
    replay.add_argument("run_id", nargs="?")
    commands = [run, diff, replay, build]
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
        for path in sorted(output.glob("*/*/manifest.json"), reverse=True):
            meta = load(path)
            title = f"{meta['experiment']} · {path.parent.name} · {meta['status']}"
            choices.append(questionary.Choice(title, value=str(path.parent)))
        value = choose(label, choices)
    if not value:
        raise ValueError(f"Missing {label.lower()}: provide a run ID or path")
    return resolve_run(output, value)


def tt_interpreter(override):
    if override:
        return override.absolute()
    if importlib.util.find_spec("pjrt_plugin_tt"):
        return Path(sys.executable)
    return TOOLCHAINS / "tt-venv/bin/python"


def smoke_test(args):
    run = args.output.resolve() / "smoke/add"
    (run / "logs").mkdir(parents=True, exist_ok=True)
    python = tt_interpreter(args.tt_python)
    env = os.environ.copy()
    simulator_env(env, run, python)
    return subprocess.run(
        [python, ROOT / "scripts/smoke.py"], cwd=run, env=env, check=False
    ).returncode


def run_experiment(args):
    if args.interactive:
        args.backend = args.backend or choose("Backend", ["cpu", "ttsim"])
        if not args.reference and args.backend == "ttsim":
            choices = []
            for path in sorted(args.output.glob("*/*/manifest.json"), reverse=True):
                meta = load(path)
                if (
                    meta["backend"] == "cpu"
                    and meta["status"] == "completed"
                    and args.experiment in (None, meta["experiment"])
                ):
                    choices.append(
                        questionary.Choice(
                            f"{meta['experiment']} · {path.parent.name}", value=str(path.parent)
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
        if args.size is not None or args.seed is not None:
            raise ValueError("--reference already supplies --size and --seed")
    if not args.experiment:
        args.experiment = choose("Experiment", list(MODELS)) if args.interactive else "tiny_cnn"
    model = MODELS[args.experiment]
    if model.forward_only and args.backward is None:
        args.backward = "none"
    if args.interactive:
        if not reference:
            args.size = args.size or int(choose("Spatial size", [str(s) for s in model.sizes]))
        dtypes = ["float32", "bfloat16"] if args.backend == "cpu" else ["bfloat16", "float32"]
        args.precision = args.precision or choose("Precision", dtypes)
        if args.backward is None:
            modes = ["native", "matmul"] if reference else ["native", "matmul", "none"]
            args.backward = choose("Backward", modes)
        if args.backend == "ttsim":
            args.tt_mode = args.tt_mode or choose("TT-XLA path", ["metadata", "default"])
            if args.noc is None:
                args.noc = choose("NoC transfer capture", ["Off", "On"]) == "On"
            if not args.fp32_acc:
                args.fp32_acc = (
                    choose("Destination accumulation", ["compiler default", "fp32"]) == "fp32"
                )
    args.backend = args.backend or "cpu"
    if args.backend == "cpu" and (args.tt_python or args.tt_mode or args.fp32_acc or args.noc):
        raise ValueError("TT-specific options require --backend ttsim")
    if args.backend == "ttsim":
        args.tt_python = tt_interpreter(args.tt_python)
    limits = {
        key: getattr(args, key)
        for key in ("atol", "rtol", "relative_l2")
        if getattr(args, key) is not None
    }
    run = prepare(
        args.output,
        args.experiment,
        args.backend,
        args.steps,
        7 if args.seed is None else args.seed,
        args.size or model.sizes[0],
        args.precision or ("float32" if args.backend == "cpu" else "bfloat16"),
        reference,
        args.tt_mode or "metadata",
        args.backward or "native",
        args.fp32_acc,
        limits,
        noc=bool(args.noc),
    )
    print(f"Run: {run}", flush=True)
    cfg = load(run / "manifest.json")
    try:
        execute(run, args.timeout, args.tt_python)
        cfg["status"] = "completed"
    except (
        OSError,
        RuntimeError,
        ValueError,
        subprocess.SubprocessError,
        KeyboardInterrupt,
    ) as exc:
        cfg.update(status="failed", error=failure(run) or str(exc) or "Interrupted")
        print(cfg["error"], file=sys.stderr)
    if (run / "logs/versions.json").exists():
        cfg["versions"] = load(run / "logs/versions.json")
    save(run / "manifest.json", cfg)
    summary = report(run)
    cfg.update(summary)
    save(run / "manifest.json", cfg)
    print(f"Report: {run / 'reports/summary.md'}")
    print(f"Events: {summary['events']} {summary['attribution']}")
    print("CPU comparison:", "pass" if summary["numeric_pass"] else "failed")
    if cfg["status"] == "failed" or not summary["events"]:
        if not summary["events"] and args.backend == "ttsim":
            print(
                "No device records. Check logs/tracy.log and run tt-profile build tracy.",
                file=sys.stderr,
            )
        return 1
    return 0 if summary["numeric_pass"] else 2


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
            args = cli.parse_args(["--output", str(args.output), "--interactive", command])
        if args.command == "build":
            target = args.target
            if not target and (args.interactive or sys.stdin.isatty()):
                target = choose("Build target", list(BUILDS))
            if not target:
                raise ValueError("Provide a build target or use -i")
            return subprocess.run(BUILDS[target], cwd=ROOT, check=False).returncode
        if args.command == "smoke":
            return smoke_test(args)
        if args.command == "run":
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
            save(candidate / "reports" / f"against-{reference.name}.json", result)
            return 0 if result["pass"] else 2
        run = saved_run(args.output, args.run_id, "Run", args.interactive)
        print(report(run))
        print(run / "reports/summary.md")
        return 0
    except KeyboardInterrupt:
        return 130
    except (ValueError, OSError, KeyError, RuntimeError, ImportError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
