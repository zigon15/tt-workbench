"""Command-line interface to TT Workbench captures and reports."""

import argparse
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
    OUTPUT,
    WORKSPACE,
    load,
    resolve_run,
    resolve_suite,
    run_id,
    save,
    saved_profile,
    suite_profile,
)
from tt_trace.campaigns import resource_summary
from tt_trace.history import PURPOSES, purpose_id
from tt_trace.patches import selection_label

from . import workspace
from .api import PROFILE_KEYS, Cancellation, SuiteRerun, catalog, run_profile
from .build import build_lock
from .config import ADAPTIVE_WORKERS, CHOICES, DEFAULT_WORKERS, SCHEDULING, default_workers
from .optimizations import MAXIMUM_PERFORMANCE, OPTIONS, SNAPSHOT_OPTIONS
from .patches import local_set, normalize_selection, patch_catalog
from .sweeps import SWEEPS, confirmation, expand_sweeps, stock_reference

BUILDS = {
    "packages": ["uv", "build", "--all-packages", "--out-dir", str(OUTPUT / "dist")],
    "viewer": ["bash", "scripts/build_viewer.sh"],
    "simulator": [sys.executable, "scripts/build_ttsim.py"],
    "tracy": ["bash", "scripts/build_tracy.sh"],
    "llvm": ["bash", "scripts/stack.sh", "llvm"],
    "stack": ["bash", "scripts/stack.sh", "build"],
    "crank": ["bash", "scripts/crank.sh", "build"],
}


def positive(value):
    if int(value) < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return int(value)


def worker_cap(value):
    return value if value == "auto" else positive(value)


def age_days(value):
    days = int(value.removesuffix("d"))
    if not 0 <= days <= 36500:
        raise argparse.ArgumentTypeError("expected an age between 0 and 36500 days")
    return days


def tolerance(value):
    if not math.isfinite(float(value)) or float(value) < 0:
        raise argparse.ArgumentTypeError("must be a finite nonnegative value")
    return float(value)


def patch_set(expected):
    def parse(name):
        try:
            kind, _ = local_set(name)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(str(exc)) from exc
        if kind != expected:
            flag = {"candidate": "--candidate", "precision": "--precision-patch"}.get(
                kind, "--patch"
            )
            raise argparse.ArgumentTypeError(f"{name} belongs to {kind}; use {flag} {name}")
        return name

    return parse


def compiler_arguments(run):
    for name, option in OPTIONS.items():
        flag = "--" + name.replace("_", "-")
        prefix = "Experimental. " if option.experimental else ""
        details = (option.help, option.tradeoff, option.recommendation)
        hint = prefix + " ".join(filter(None, details))
        if option.requires_patch:
            hint += f" Requires --patch {option.requires_patch}."
        if type(option.choices[0]) is bool:
            run.add_argument(flag, action=argparse.BooleanOptionalAction, help=hint)
        else:
            run.add_argument(flag, type=type(option.choices[0]), choices=option.choices, help=hint)


def benchmark_commands(subs):
    from .tiers import DEFAULT_TIER, FRONTEND_LABELS, TIER_SWEEPS, TIERS

    command = subs.add_parser("benchmark", help="benchmark Focus (default), Tune or Full")
    actions = command.add_subparsers(dest="action", required=True)
    for action in ("validate", "run", "report"):
        p = actions.add_parser(action)
        p.add_argument("--output", type=Path, default=argparse.SUPPRESS)
        p.add_argument("--json", action="store_true")
        if action == "report":
            p.add_argument("id")
            p.add_argument("--baseline", help="compare with a completed benchmark ID")
            p.add_argument(
                "--refresh-cosines",
                action="store_true",
                help="add missing CPU output cosines from retained tensors in a completed benchmark",
            )
            continue
        workspace.options(p)
        p.add_argument("--allow-dirty", action="store_true", default=argparse.SUPPRESS)
        p.add_argument(
            "--overlap",
            action="store_true",
            help="share workers and RAM across independent fixed TT-XLA stages, prioritising inference",
        )
        p.add_argument(
            "--async-reports",
            action="store_true",
            help="with --overlap, release simulation slots while one reporter retains reserved RAM",
        )
        p.add_argument(
            "tier",
            nargs="?",
            choices=TIERS,
            default=DEFAULT_TIER,
            help="Focus (default): 3 training captures; Tune: 6; Full: training and inference on 8 models",
        )
        p.add_argument(
            "--frontend",
            choices=tuple(FRONTEND_LABELS),
            help="Full runs both frontends by default. Focus and Tune support only xla.",
        )
        mode = p.add_mutually_exclusive_group()
        mode.add_argument(
            "--inference-only",
            dest="mode",
            action="store_const",
            const="inference",
            help="Focus or Tune: run evaluation instead of training",
        )
        mode.add_argument(
            "--backward-only",
            dest="mode",
            action="store_const",
            const="backward",
            help="Focus or Tune: run native forward and backward in one training capture",
        )
        mode.add_argument(
            "--include-inference",
            "--include-backward",
            dest="mode",
            action="store_const",
            const="both",
            help="run training and separate evaluation",
        )
        p.add_argument(
            "--stack", choices=CHOICES["stack"], help="TT-XLA stack (default: reference)"
        )
        p.add_argument(
            "--workers",
            type=worker_cap,
            help="TT-XLA concurrency cap within the RAM budget (auto or positive integer; "
            f"default {DEFAULT_WORKERS}). Use 1 for isolated host timings. TT-Crank runs serially.",
        )
        p.add_argument(
            "--tt-mode",
            choices=CHOICES["tt_mode"],
            help="TT-XLA: default for performance (benchmark default); metadata for source "
            "diagnostics, which can repeat backward work. The executor sweep tests both.",
        )
        p.add_argument(
            "--crank-execution",
            choices=("eager", "regional", "compiled"),
            help="TT-Crank execution (default: eager)",
        )
        p.add_argument(
            "--crank-optimization-level",
            type=int,
            choices=CHOICES["optimization_level"],
            help="Full: TT-Crank regional or compiled optimization level (default: 0)",
        )
        p.add_argument(
            "--compiler-sweep", choices=TIER_SWEEPS, help="screen and confirm XLA inference"
        )
        trace = p.add_mutually_exclusive_group()
        trace.add_argument(
            "--screen",
            dest="confirm",
            action="store_false",
            default=None,
            help="omit confirmation after screening",
        )
        trace.add_argument(
            "--confirm",
            action="store_true",
            default=None,
            help="confirm shortlisted inference trials with full traces",
        )
        p.add_argument(
            "--patch",
            action="append",
            metavar="SET",
            help="optional XLA patch set; repeat in application order",
        )
        if action == "run":
            p.add_argument("--background", action="store_true")
            p.add_argument(
                "--approve-full",
                action="store_true",
                help="explicitly approve Full with optional patches after ResNet-18 review",
            )
        compiler_arguments(p.add_argument_group("fixed XLA candidate"))


def parser():
    cli = argparse.ArgumentParser(prog="tt-profile", description=__doc__)
    cli.add_argument(
        "--output", type=Path, default=DEFAULT_RUNS, help="run store (default: %(default)s)"
    )
    cli.add_argument("--allow-dirty", action="store_true", help="accept uncommitted changes once")
    subs = cli.add_subparsers(dest="command")
    from . import npe
    from .campaign_cli import add_commands

    add_commands(subs)
    npe.add_commands(subs)
    workspace.add_commands(subs)
    benchmark_commands(subs)
    compilation = subs.add_parser(
        "compilation", help="inspect capture, suite or campaign cache statistics"
    )
    compilation.add_argument("id")
    compilation.add_argument("--json", action="store_true")
    compilation.add_argument("--output", type=Path, default=argparse.SUPPRESS)
    memory = subs.add_parser("memory", help="inspect saved L1 and DRAM occupancy by dispatch")
    memory.add_argument("id")
    memory.add_argument("--step", type=int)
    memory.add_argument("--dispatch", type=int)
    memory.add_argument(
        "--events", action="store_true", help="check address and circular buffer trace coverage"
    )
    memory.add_argument("--json", action="store_true", help="include per-core and per-channel rows")
    memory.add_argument("--output", type=Path, default=argparse.SUPPRESS)
    analysis = subs.add_parser("analyse", help="inspect compiler and dispatch evidence offline")
    analysis.add_argument("run_id")
    analysis.add_argument("--baseline")
    analysis.add_argument("--step", type=int)
    analysis.add_argument("--phase", choices=("forward", "backward"))
    analysis.add_argument("--module")
    analysis.add_argument(
        "--probes", action="store_true", help="show saved ReLU and BatchNorm checks"
    )
    analysis.add_argument("--export", type=Path)
    analysis.add_argument("--output", type=Path, default=argparse.SUPPRESS)
    sweep = subs.add_parser("sweep", help="preview or save a compiler sweep matrix")
    sweep.add_argument("matrix", type=Path)
    sweep.add_argument("--save", type=Path, metavar="SUITE_JSON")
    sweep.add_argument("--output", type=Path, default=argparse.SUPPRESS)
    board = subs.add_parser("leaderboard", help="rank comparable device spans across saved suites")
    board.add_argument("--output", type=Path, default=argparse.SUPPRESS)
    board.add_argument("--model")
    board.add_argument("--size", type=positive)
    board.add_argument("--campaign")
    board.add_argument("--include-excluded", action="store_true")
    board.add_argument("--target", type=float, default=90)
    board.add_argument("--export", type=Path)
    board.add_argument("--json", action="store_true")
    action = board.add_mutually_exclusive_group()
    for name in ("preset", "baseline", "preferred"):
        action.add_argument("--" + name, metavar="RUN_ID")
    options = subs.add_parser("options", help="describe available profile settings as JSON")
    history = subs.add_parser(
        "history", help="preview legacy history categories or classify saved runs"
    )
    history.add_argument("--output", type=Path, default=argparse.SUPPRESS)
    history.add_argument("ids", nargs="*", help="saved run or suite IDs in this store")
    history.add_argument("--json", action="store_true")
    target = history.add_mutually_exclusive_group()
    target.add_argument(
        "--purpose",
        type=purpose_id,
        choices=(*PURPOSES, "unclassified"),
        metavar="{performance,verification,experiment,diagnostic,unclassified}",
    )
    target.add_argument(
        "--automatic",
        action="store_true",
        help="remove classification overrides for the selected IDs",
    )
    action = history.add_mutually_exclusive_group()
    action.add_argument("--dry-run", action="store_true", help="preview only (default)")
    action.add_argument("--apply", action="store_true", help="write reversible history sidecars")
    sets = subs.add_parser("patches", help="list standard fixes and optional patch sets by purpose")
    sets.add_argument("--json", action="store_true")
    checks = subs.add_parser("regressions", help="check a saved private aligned TT-XLA build")
    workspace.options(checks)
    checks.add_argument("suite_id", help="suite with the native aligned candidates")
    checks.add_argument("--only", choices=("compiler", "operator", "host"))
    checks.add_argument("--allow-dirty", action="store_true", default=argparse.SUPPRESS)
    checks.add_argument("--output", type=Path, default=argparse.SUPPRESS)
    cache = subs.add_parser("cache", help="preview or trim unused patched TT-XLA build products")
    workspace.options(cache)
    cache.add_argument("--output", type=Path, default=argparse.SUPPRESS)
    cache.add_argument("--stack", choices=("reference", "aligned"), default="reference")
    retention = cache.add_mutually_exclusive_group()
    retention.add_argument("--days", type=positive, default=7, help="minimum idle age (default 7)")
    retention.add_argument("--auto-days", type=int, help="set automatic retention; 0 disables")
    cache.add_argument("--yes", action="store_true", help="apply cleanup or change policy")
    cache.add_argument("--json", action="store_true")
    build = subs.add_parser("build", help="prepare a simulator, tools or compiler environment")
    workspace.options(build)
    build.add_argument("target", choices=BUILDS)
    build.add_argument("--stack", choices=CHOICES["stack"])
    smoke = subs.add_parser("smoke", help="run a Blackhole addition using the simulator")
    workspace.options(smoke)
    smoke.add_argument("--frontend", choices=("xla", "crank"), default="xla")
    smoke.add_argument("--stack", choices=CHOICES["stack"])
    smoke.add_argument("--allow-dirty", action="store_true", default=argparse.SUPPRESS)
    smoke.add_argument("--output", type=Path, default=argparse.SUPPRESS)
    run = argparse.ArgumentParser(add_help=False)
    workspace.options(run)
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
    run.add_argument("--frontend", choices=CHOICES["frontend"], help="PyTorch integration")
    run.add_argument(
        "--stack", choices=CHOICES["stack"], help="TT-XLA compiler stack; Crank uses aligned"
    )
    run.add_argument(
        "--execution",
        choices=CHOICES["execution"],
        help="Crank: eager (default), regional (allow graph breaks), or compiled (full graph). "
        "CPU also supports regional execution. TT-XLA captures use compiled graphs.",
    )
    run.add_argument(
        "--refresh-fixture",
        action=argparse.BooleanOptionalAction,
        help="regenerate and replace the cached CPU fixture and eager outputs",
    )
    run.add_argument(
        "--kernel-cache",
        choices=CHOICES["kernel_cache"],
        help="TT-Metal cache scope: shared (default), isolated by slot, campaign or transient overlay control",
    )
    run.add_argument(
        "--probe-batchnorm",
        metavar="PATTERN",
        help="check compiled Crank BatchNorm2d calls against CPU with matching local inputs and gradients",
    )
    run.add_argument(
        "--probe-relu",
        metavar="PATTERN",
        help="compare native training activations and gradients at matching ReLU modules "
        "(e.g. 'layer4.*' or '*'); excludes this diagnostic run from ranking",
    )
    run.add_argument(
        "--jit-diagnostics",
        action=argparse.BooleanOptionalAction,
        help="request verbose TT-Metal cache logs; excludes the capture from ranking",
    )
    instrumentation = run.add_mutually_exclusive_group()
    instrumentation.add_argument(
        "--noc",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="instrument TT-Metal kernels to record NoC transfers and cores",
    )
    instrumentation.add_argument(
        "--capture-mode",
        choices=("minimal", "benchmark", "full"),
        help="TT-Sim: operations only, device cycles, or cycles plus NoC traffic",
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
        help="TT-XLA: metadata for source diagnostics (profile default, can repeat backward work) "
        "or default for performance",
    )
    run.add_argument(
        "--profiler-program-support-count",
        type=positive,
        help="device profiler buffer program count",
    )
    run.add_argument(
        "--maximum-performance",
        action="store_true",
        help="try level 2, HiFi4, FP32, constant evaluation and native fusion passes; "
        "explicit flags take precedence; check numerical results",
    )
    compiler_arguments(run)
    for flag in ("atol", "rtol", "relative-l2"):
        run.add_argument(f"--{flag}", type=tolerance, help="override the limit before running")
    deadline = run.add_mutually_exclusive_group()
    deadline.add_argument(
        "--timeout", type=positive, help="worker time limit in seconds (default unlimited)"
    )
    deadline.add_argument("--no-timeout", action="store_true", help="remove a saved time limit")
    suite = subs.add_parser("suite", parents=[run], help="profile a selection of models")
    suite.add_argument(
        "--screen",
        action="store_true",
        help="screen TT-Sim inference variants with device timing, one warm-up and one measured step",
    )
    suite.add_argument(
        "--confirm",
        metavar="SUITE_ID",
        help="repeat the top three passing trials per workload and the control with full traces; "
        "use --workers 1 for final verification",
    )
    suite.add_argument(
        "--compiler-sweep",
        action="append",
        choices=SWEEPS,
        help="expand each BF16 inference workload into named trials; repeat to run independent "
        "sweeps in the same worker pool",
    )
    suite.add_argument(
        "--models",
        nargs="+",
        metavar="MODEL",
        help="benchmark names or, with --rerun, saved MODEL--VARIANT keys: "
        + ", ".join(benchmark_names())
        + ". Layer diagnostics: "
        + ", ".join(name for name, spec in MODELS.items() if spec.submodule)
        + ". Standalone diagnostics (select one alone): "
        + ", ".join(name for name, spec in MODELS.items() if spec.standalone_diagnostic),
    )
    suite.add_argument(
        "--workers",
        help=f"concurrency cap (auto or positive integer; default {DEFAULT_WORKERS}, adaptive {ADAPTIVE_WORKERS})",
    )
    suite.add_argument(
        "--adaptive-workers",
        action=argparse.BooleanOptionalAction,
        help="use live RAM, swap pressure and past peaks to admit queued captures",
    )
    suite.add_argument(
        "--ram-target",
        type=positive,
        metavar="PERCENT",
        help="adaptive RAM target (1–90, default 80)",
    )
    suite.add_argument("--fail-fast", action=argparse.BooleanOptionalAction, default=None)
    suite.add_argument("--retry", help="retry unfinished or failed models from a suite")
    suite.add_argument(
        "--rerun", metavar="SUITE_ID", help="rerun --models within this suite using saved settings"
    )
    suite.add_argument("--baseline", help="suite ID for comparison in Explorer")
    suite.add_argument(
        "--patch",
        dest="performance_patches",
        action="append",
        metavar="SET",
        help="select an optional set by name; repeat in application order (see tt-profile patches)",
    )
    suite.add_argument(
        "--candidate",
        dest="performance_patches",
        action="append",
        type=patch_set("candidate"),
        metavar="SET",
        help="select a candidate correctness fix from patches/candidates/SET",
    )
    suite.add_argument(
        "--precision-patch",
        dest="performance_patches",
        action="append",
        type=patch_set("precision"),
        metavar="SET",
        help="select an optional numerical precision patch from patches/precision/SET",
    )
    suite.add_argument(
        "--no-patches",
        action="store_true",
        help="clear all optional patches; keep standard fixes",
    )
    run = subs.add_parser("run", parents=[run], help="capture a training or inference experiment")
    run.add_argument("experiment", choices=MODELS, nargs="?")
    run.add_argument("--reference", help="reuse a CPU run's fixture, seed and shape")
    for capture in (run, suite):
        capture.add_argument(
            "--purpose",
            type=purpose_id,
            choices=tuple(PURPOSES),
            metavar="{performance,verification,experiment,diagnostic}",
            help="required for new custom captures; retries and reruns inherit the original category",
        )
        capture.add_argument("--investigation", help="group related checks under a common name")
    diff = subs.add_parser("compare", help="compare tensors from two runs")
    diff.add_argument("reference")
    diff.add_argument("candidate")
    diff.add_argument(
        "--model-only", action="store_true", help="compare model tensors across probe selections"
    )
    replay = subs.add_parser("replay", help="rebuild reports offline from a run ID or path")
    replay.add_argument("run_id")
    best = subs.add_parser("best", help="print the fastest passing standard build preset as JSON")
    best.add_argument("suite_id")
    cancel = subs.add_parser("cancel", help="stop selected queued or running captures in a suite")
    cancel.add_argument("suite_id")
    cancel.add_argument("--models", nargs="+", required=True, metavar="KEY")
    archive = subs.add_parser("archive", help="compact saved runs in place, retaining comparisons")
    archive.add_argument("ids", nargs="*", metavar="ID", help="run or suite IDs in this store")
    archive.add_argument("--models", nargs="+", help="current suite model or variant keys")
    archive.add_argument("--previous-only", action="store_true", help="only prior suite attempts")
    selection = archive.add_mutually_exclusive_group()
    selection.add_argument(
        "--superseded",
        action="store_true",
        help="select older runs with a newer matching trace at least 5%% faster",
    )
    selection.add_argument(
        "--review",
        action="store_true",
        help="preview redundant verification captures and experiments or diagnostics for review",
    )
    archive.add_argument(
        "--explain",
        action="store_true",
        help="with --review, show all attempts, protection reasons and space estimates (read only)",
    )
    archive.add_argument(
        "--json", action="store_true", help="emit the read-only --review --explain report as JSON"
    )
    archive.add_argument(
        "--resolved",
        action="store_true",
        help="confirm the named experimental or diagnostic captures are resolved",
    )
    archive.add_argument(
        "--older-than",
        type=age_days,
        metavar="DAYS",
        help="minimum age with --review or --superseded (default 7 days)",
    )
    archive.add_argument(
        "--keep",
        action="append",
        default=[],
        metavar="ID",
        help="protect a run or suite during --review or --superseded",
    )
    action = archive.add_mutually_exclusive_group()
    action.add_argument("--dry-run", action="store_true", help="preview only (default)")
    action.add_argument(
        "--yes", action="store_true", help="permanently remove raw files after verification"
    )
    for sub in (run, suite, diff, replay, build, options, best, archive, cancel):
        sub.add_argument("--output", type=Path, default=argparse.SUPPRESS)
    return cli


def terminal(update, statuses=None):
    prefix = f"{update.model}: " if update.model else ""
    match update.event:
        case "resources":
            print(resource_summary(update.sample), flush=True)
        case "suite":
            print(f"Suite: {update.path}", flush=True)
            print(f"{len(update.models)} queued · up to {update.workers} workers", flush=True)
            if statuses is not None:
                statuses.update(dict.fromkeys(update.models, "queued"))
            if update.rerun_path:
                print(f"Rerun: {update.rerun_path}", flush=True)
        case "suite_report":
            if update.rerun_status:
                print(f"Selected models: {update.rerun_status}", flush=True)
            print(f"Suite: {update.path} {update.status}", flush=True)
        case "model":
            counts = ""
            if statuses is not None:
                statuses[update.model] = update.status
                current = list(statuses.values())
                running, queued = current.count("running"), current.count("queued")
                counts = f" · {running} running, {queued} queued, {len(current) - running - queued} finished"
            print(f"{prefix}{update.status}{counts}", flush=True)
        case "progress":
            print(prefix + update.message, flush=True)
        case "activity":
            peak = update.peak_host_rss_bytes
            memory = f" · peak host RSS {peak / 1024**2:.1f} MiB" if peak else ""
            warning = "Warning: no recent log activity · " if update.warning else ""
            print(
                f"{prefix}{warning}{update.stage} · {update.elapsed_s}s elapsed · last activity {update.idle_s}s ago{memory}",
                flush=True,
            )
        case "run":
            print(f"Run: {update.path}", flush=True)
        case "error":
            print(prefix + update.message, file=sys.stderr)
        case "report":
            print(f"Report: {update.path}")
            print(f"Events: {update.events} {update.attribution}")
            print("CPU comparison:", "pass" if update.numeric_pass else "failed")
            if update.training_quality:
                print(f"Training quality (provisional): {update.training_quality}")


def request_from_args(args):
    """Apply explicit flags to a preset. The profiler validates the merged request."""
    values = {k: v for k, v in vars(args).items() if k in PROFILE_KEYS and v is not None}
    if args.command == "suite" and args.no_patches and args.performance_patches:
        raise ValueError(
            "--no-patches cannot be combined with --candidate, --precision-patch or --patch"
        )
    if args.command == "suite" and args.confirm:
        if (
            args.models
            or args.retry
            or args.rerun
            or args.config
            or args.screen
            or args.compiler_sweep
            or args.performance_patches
            or args.no_patches
            or args.maximum_performance
            or args.capture_mode
            or args.baseline
            or args.fail_fast is not None
            or values.keys() - {"timeout", "name", "description"}
        ):
            raise ValueError("Confirmation uses saved variants and fixed full-trace settings")
        data = confirmation(resolve_suite(args.output, args.confirm))
    else:
        data = {"version": 1}
    if args.capture_mode:
        values.update(device_timing=args.capture_mode != "minimal", noc=args.capture_mode == "full")
    elif args.noc is not None:
        values["device_timing"] = args.noc or args.purpose == "benchmark"
    if args.command == "suite" and args.screen and (args.retry or args.rerun):
        raise ValueError("Use --screen with a new suite")
    if (
        args.command == "suite"
        and args.compiler_sweep
        and (args.rerun or args.retry or args.maximum_performance or values.keys() & OPTIONS.keys())
    ):
        raise ValueError("Use a new sweep with compiler settings supplied by the preset")
    if args.maximum_performance:
        values = {**MAXIMUM_PERFORMANCE, **values}
        if values["const_eval"] is False and args.const_eval_cpu is None:
            values.pop("const_eval_cpu")
    if (
        args.command == "suite"
        and (args.performance_patches or args.no_patches)
        and (args.rerun or args.retry)
    ):
        raise ValueError("Reruns and retries reuse saved patches; start a new suite to change them")
    if args.command == "suite" and args.rerun is not None:
        options = (
            args.config,
            args.retry,
            args.workers,
            args.adaptive_workers,
            args.ram_target,
            args.fail_fast,
            args.baseline,
        )
        if not args.models or args.no_timeout or values or any(v is not None for v in options):
            raise ValueError("Use --rerun SUITE_ID with --models and no configuration overrides")
        return SuiteRerun(args.rerun, tuple(args.models))
    if args.config:
        if str(args.config) == "-":
            data = (
                json.loads(args.stdin_json) if hasattr(args, "stdin_json") else json.load(sys.stdin)
            )
        else:
            data = load(args.config)
        if not isinstance(data, dict):
            raise ValueError("Expected a JSON object in --config")
    if "format" in data and "run_id" in data:
        data = saved_profile(data)

    def override(profile):
        result = {**profile, **values}
        if args.purpose == "benchmark":
            result.setdefault("warmup", 0)
            result.setdefault("steps", 1)
            result.setdefault("device_timing", True)
            result.setdefault("noc", False)
        if args.command == "suite" and (args.performance_patches or args.no_patches):
            for key in SNAPSHOT_OPTIONS:
                result.pop(key, None)
        if values.get("frontend") == "crank":
            if "tt_mode" not in values:
                result.pop("tt_mode", None)
            if "stack" not in values:
                result.pop("stack", None)
        if args.no_timeout:
            result.pop("timeout", None)
        if values.get("device_timing") is False and args.profiler_program_support_count is None:
            result.pop("profiler_program_support_count", None)
        return result

    if args.command == "run":
        if "profiles" in data:
            raise ValueError("Use tt-profile suite for a suite preset or patched capture")
        return override(data)
    if sum(map(bool, (args.models, args.retry, args.config, args.confirm))) != 1:
        raise ValueError("Specify one of --models, --config, --confirm or --retry")
    if args.retry:
        data = suite_profile(resolve_suite(args.output, args.retry), retry=True)
    elif args.models:
        data["profiles"] = [{"version": 1, "experiment": m} for m in args.models]
    if not isinstance(data.get("profiles"), list):
        raise TypeError("Expected a suite with profiles")
    data = normalize_selection(data)
    if args.performance_patches or args.no_patches:
        data.pop("patch_snapshot", None)
        data.pop("performance_patches", None)
        if args.performance_patches:
            data["performance_patches"] = args.performance_patches
    was_adaptive = data.get("adaptive_workers", False)
    if args.adaptive_workers is False:
        data.pop("ram_target", None)
    for key in ("name", "description", *SCHEDULING, "fail_fast", "baseline"):
        value = getattr(args, key)
        values.pop(key, None)
        if value is not None:
            data[key] = int(value) if key == "workers" and value != "auto" else value
    if args.screen:
        if "device_timing" in values and (not values["device_timing"] or values["noc"]):
            raise ValueError("--screen requires benchmark capture mode")
        values.update(device_timing=True, noc=False)
        values.setdefault("warmup", 1)
        values.setdefault("steps", 1)
    if (
        (args.screen or args.compiler_sweep or args.confirm)
        and args.workers is None
        and (not data.get("adaptive_workers") or (args.confirm and not was_adaptive))
    ):
        # An input preset can be a single-worker reference. New searches use
        # the suite default unless the caller requests a limit for this search.
        data["workers"] = default_workers(data)
    data["profiles"] = [override(p) for p in data["profiles"]]
    if args.screen and any(
        p.get("backend") != "ttsim" or p.get("backward") != "none" for p in data["profiles"]
    ):
        raise ValueError("--screen requires TT-Sim inference")
    if args.compiler_sweep:
        return expand_sweeps(data, args.compiler_sweep)
    return data


def run_experiment(args):
    request = request_from_args(args)
    if isinstance(request, dict):
        args.output = workspace.selected_store(args.output, [request])
    print(workspace.destination(args.output), file=sys.stderr, flush=True)
    lock = threading.Lock()
    cancelled = Cancellation()
    statuses = {}
    last_reason = None

    def emit(update):
        nonlocal last_reason
        with lock:
            if args.json:
                data = {k: v for k, v in asdict(update).items() if v is not None}
                print(json.dumps({"event": update.event, **data}, default=str), flush=True)
            else:
                if update.event == "resources":
                    reason = update.sample["reason"]
                    if reason == last_reason and not update.sample["started"]:
                        return
                    last_reason = reason
                terminal(update, statuses)

    previous = {
        s: signal.signal(s, lambda *_: cancelled.cancel()) for s in (signal.SIGINT, signal.SIGTERM)
    }
    try:
        return run_profile(
            request,
            output=args.output,
            on_progress=emit,
            purpose=args.purpose,
            investigation=args.investigation,
            cancelled=cancelled,
            allow_dirty=args.allow_dirty,
        ).code
    finally:
        for s, handler in previous.items():
            signal.signal(s, handler)


def history_command(args):
    from collections import Counter

    from tt_trace.history import LABELS, catalogue, classify_many, migration

    entries = list(catalogue(args.output, linked=False))
    if args.ids:
        if not (args.automatic or args.purpose):
            raise ValueError("Choose --purpose or --automatic with IDs")
        selected = set(args.ids)
        entries = [entry for entry in entries if entry.path.name in selected]
        if Counter(e.path.name for e in entries) != Counter(selected):
            raise ValueError("Unknown or ambiguous run ID in the selected store")
        changes = [(entry, args.purpose) for entry in entries]
    else:
        if args.automatic or args.purpose:
            raise ValueError("Specify the run IDs to reclassify")
        changes = list(migration(entries))
    rows = [
        {
            "id": e.path.name,
            "category": LABELS[p] if p else "Automatic",
            "reason": "explicit selection" if args.ids else e.classification[1],
        }
        for e, p in changes
    ]
    counts = Counter(e.label for e in entries)
    if args.apply:
        classify_many(args.output, changes)
    if args.json:
        print(json.dumps({"counts": counts, "changes": rows, "applied": args.apply}))
    else:
        for row in rows:
            print(f"{row['id']} → {row['category']} · {row['reason']}")
        print("Current categories:", ", ".join(f"{key}: {n}" for key, n in sorted(counts.items())))
        print(
            f"{len(rows)} changes. "
            + ("Applied." if args.apply else "Preview only. Use --apply to save.")
        )
    return 0


def archive_command(args):
    from tt_trace.archive import archive_runs, plan_archive
    from tt_trace.retention import review, superseded

    if args.resolved and not (args.review and args.ids):
        raise ValueError("Use --resolved with --review and explicit capture IDs")
    days = args.older_than if args.older_than is not None else 7
    if args.explain or args.json:
        if (
            not (args.explain and args.review)
            or args.yes
            or args.ids
            or args.models
            or args.previous_only
        ):
            raise ValueError(
                "Use --review --explain for a read-only store report without IDs or --yes"
            )
        from tt_trace.cleanup import cleanup_report

        report = cleanup_report(args.output, days, args.keep)
        if args.json:
            print(json.dumps(report))
            return 0
        for row in report["captures"]:
            size = row["size_bytes"]
            removable = row["removable_bytes"]
            usage = f"{size / 2**20:,.1f} MiB" if size is not None else "unknown size"
            if removable:
                usage += f", up to {removable / 2**20:,.1f} MiB removable"
            print(
                f"{row['decision']} · {row['id']} · {row['category']} · {row['status']} · {usage}"
            )
            print("  " + "; ".join([*row["notes"], *row["reasons"]]))
        for decision, total in report["totals"].items():
            print(
                f"{decision}: {total['captures']} captures, {total['size_bytes'] / 2**30:.2f} GiB measured, {total['unknown_sizes']} unknown"
            )
        amount = report["totals"].get("Eligible", {}).get("removable_bytes", 0)
        print(
            f"Host RAM: {report['rss_overruns']} over reservation, {report['rss_unknown']} missing peak or reservation."
        )
        if "Inspect" in report["totals"]:
            print(
                "Inspect: confirm abandoned work or a replacement manually. Excluded from Eligible."
            )
        print(f"Read only. Eligible: up to {amount / 2**30:.2f} GiB before archive overhead.")
        return 0
    if args.review:
        if args.models or args.previous_only or (args.yes and not args.ids):
            raise ValueError(
                "Use --review with explicit capture IDs for --yes, without --models or --previous-only"
            )
        options = {
            identifier: (purpose, reason)
            for identifier, purpose, reason in review(args.output, days, args.keep)
        }
        if invalid := set(args.ids) - options.keys():
            raise ValueError(f"Protected or ineligible capture: {min(invalid)}")
        plans = []
        for identifier in dict.fromkeys(args.ids or options):
            purpose, reason = options[identifier]
            if args.yes and not args.resolved and purpose != "verification":
                raise ValueError("Confirm the investigation is complete with --resolved")
            print(f"{identifier}: {reason}")
            plans.append(plan_archive(args.output, [identifier]))
    elif args.superseded:
        if args.ids or args.models or args.previous_only:
            raise ValueError("Use --superseded without IDs, --models or --previous-only")
        plans = []
        for name, models, evidence in superseded(args.output, days, args.keep):
            print(*evidence, sep="\n")
            plans.append(plan_archive(args.output, [name], models=models))
    else:
        if args.keep or args.older_than is not None:
            raise ValueError("--keep and --older-than require --review or --superseded")
        plans = [
            plan_archive(
                args.output, args.ids, models=args.models or (), previous_only=args.previous_only
            )
        ]
    captures = [c for p in plans for c in p.captures]
    for c in captures:
        print(
            f"{run_id(c.path)}: {c.size:,} bytes on disk, up to {c.removable:,} bytes reclaimable"
        )
    if not captures:
        print("No captures to archive.")
    elif args.review and not args.yes:
        print(
            "Preview only. Review the evidence, then specify capture IDs with --review --yes. "
            "Experiments and diagnostics also require --resolved. Raw traces and tensors are permanently discarded."
        )
    elif not args.yes:
        print("Preview only. Use --yes to permanently discard raw traces and result tensors.")
    else:
        saved = sum(
            archive_runs(p, lambda i, n, name: print(f"[{i}/{n}] {name}", flush=True))
            for p in plans
        )
        print(f"Archived {len(captures)} captures; freed {saved:,} bytes.")
    return 0


def leaderboard_command(args):
    from tt_trace.leaderboard import export, leaderboard, pin, preset

    rows = leaderboard(
        args.output,
        model=args.model,
        size=args.size,
        campaign=args.campaign,
        include_excluded=args.include_excluded,
        target=args.target,
    )
    if args.export:
        export(rows, args.export)
    key = args.preset or args.baseline or args.preferred
    if key:
        row = next((r for r in rows if r["run_id"] == key), None)
        if not row:
            raise ValueError("Choose a listed capture ID")
        if args.preset:
            print(json.dumps(preset(row), indent=2))
        else:
            pin(args.output, row, "baseline" if args.baseline else "preferred")
        return 0
    if args.json:
        print(json.dumps(rows))
    else:
        print("Group      Trace    Build     Rank  Span (cycles)  Saved     Capture")
        for r in rows:
            saved = r["baseline_saved_pct"]
            pct = f"{saved:.2f}%" if saved is not None else "—"
            label = selection_label(r["patch_categories"])
            print(
                f"{r['group'][:9]}  {r['capture']:7}  {'patched' if r['patches'] else 'standard':8}  "
                f"{r['rank'] or '—':>4}  {r['span_cycles'] or '—':>13}  {pct:>7}   {r['run_id']}  "
                + (f"[{label}] " if label else "")
                + ", ".join(r["excluded"])
            )
    return 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    try:
        workspace.attach()
        if (
            any(
                item.split("=", 1)[0] in ("--isolated", "--revision", "--snapshot") for item in argv
            )
            and "workspace" not in argv
            and not workspace.current()
            and not {"--help", "-h"}.intersection(argv)
        ):
            return workspace.delegate(argv)
        cli = parser()
        args = cli.parse_args(argv)
        workspace.require_capture_purpose(args.command, args)
        if (
            args.command == "benchmark"
            and args.action == "run"
            and args.tier == "full"
            and args.patch
            and not args.approve_full
        ):
            raise ValueError(
                "Review the ResNet-18 results and explicitly approve with --approve-full"
            )
        if workspace.use_managed(args):
            return workspace.delegate(argv, stdin_json=getattr(args, "stdin_json", None))
        routed = workspace.route(args)
        if routed is not None:
            return routed
        if args.command is None:
            cli.print_help()
            return 0
        if args.command == "npe":
            from .npe import dispatch

            return dispatch(args)
        if args.command == "memory":
            from .memory import report

            return report(resolve_run(args.output, args.id), args)
        if args.command == "benchmark":
            from .tiers import dispatch

            return dispatch(args)
        if args.command == "campaign":
            from .campaign_cli import dispatch

            return dispatch(args)
        if args.command == "leaderboard":
            return leaderboard_command(args)
        if args.command == "regressions":
            from .regressions import command

            return command(args, terminal)
        if args.command == "cache":
            from .build_cache import command

            return command(args)
        if args.command == "compilation":
            from tt_trace.compilation import rows, summary

            results = rows(args.output, args.id)
            if args.json:
                print(json.dumps(results))
            else:
                for result in results:
                    print(f"{result['run_id']} · {summary(result)}")
            return 0
        if args.command == "analyse":
            from tt_trace.effectiveness import inspect_capture
            from tt_trace.reports import bundle

            filters = {"step": args.step, "phase": args.phase, "module": args.module}
            path = resolve_run(args.output, args.run_id)
            if args.probes:
                from tt_trace.checks import read_checks

                if args.baseline:
                    raise ValueError("Probes cannot be used for timing comparisons")
                checks = read_checks(path).get("tensors", [])
                result = {
                    "probes": [
                        row
                        for row in checks
                        if row.get("probe")
                        and all(v is None or row.get(k) == v for k, v in filters.items())
                    ]
                }
                if not result["probes"]:
                    raise ValueError(
                        "No matching checks. Capture with --probe-relu or --probe-batchnorm"
                    )
            else:
                result = inspect_capture(path, **filters)
            if args.baseline:
                from tt_trace.bottlenecks import differences
                from tt_trace.ranking import capture_meta, exclusions, workload

                baseline = resolve_run(args.output, args.baseline)
                left, right = [capture_meta(p) for p in (baseline, path)]
                if workload(left) != workload(right) or exclusions(left) or exclusions(right):
                    raise ValueError("Choose matched eligible captures for a timing comparison")
                result.update(differences(inspect_capture(baseline, **filters), result))
            if args.export:
                bundle(args.export, result, result.keys())
            else:
                print(json.dumps(result, indent=2))
            return 0
        if args.command == "sweep":
            from .matrix import preview

            matrix = load(args.matrix)
            data = matrix["config"]
            if isinstance(data, str):
                data = load(args.matrix.parent / data)
            result = preview(data, matrix["sweep"], args.output)
            print(json.dumps(result, indent=2))
            if not result["suite"]["profiles"]:
                return 1
            if args.save:
                save(args.save, result["suite"])
            return 0
        if args.command == "options":
            print(json.dumps(catalog()))
            return 0
        if args.command == "patches":
            sets = patch_catalog()
            if args.json:
                print(json.dumps(sets))
            else:
                for stack, label in (
                    ("reference", "reference"),
                    ("aligned", "aligned TT-XLA"),
                    ("crank", "TT-Crank"),
                ):
                    names = sets["fix_sets"].get(stack, {})
                    print(f"Standard fixes ({label}):", ", ".join(names) or "none")
                print("Candidate fixes:", ", ".join(sets["candidate_patches"]) or "none")
                print("Performance experiments:", ", ".join(sets["performance_patches"]) or "none")
                print("Precision patches:", ", ".join(sets["precision_patches"]) or "none")
            return 0
        if args.command == "history":
            return history_command(args)
        if args.command == "archive":
            return archive_command(args)
        if args.command == "cancel":
            from .scheduler import request_cancel

            request_cancel(resolve_suite(args.output, args.suite_id, linked=False), args.models)
            print("Cancellation requested:", ", ".join(args.models))
            return 0
        if args.command == "best":
            print(json.dumps(stock_reference(resolve_suite(args.output, args.suite_id)), indent=2))
            return 0
        if args.command == "build":
            target = args.target
            command = BUILDS[target]
            if args.stack == "aligned" and target == "stack":
                command = ["bash", "scripts/stack.sh", "--aligned", "build"]
            elif args.stack == "aligned" and target == "tracy":
                command = [*command, "aligned"]
            elif args.stack == "aligned" and target == "simulator":
                command = [*command, "--aligned"]
            elif args.stack and (
                target not in ("stack", "tracy", "simulator") or args.stack != "reference"
            ):
                raise ValueError(
                    "Use --stack with build stack, or --stack aligned with tracy or simulator"
                )
            with build_lock(target in ("stack", "crank", "llvm", "simulator", "tracy")):
                if target == "crank":
                    from .crank_stack import install_crank

                    return install_crank(command)
                return subprocess.run(command, cwd=WORKSPACE, check=False).returncode
        if args.command == "smoke":
            from .build import smoke_test

            return smoke_test(args.output, args.allow_dirty, terminal, args.frontend, args.stack)
        if args.command in ("run", "suite"):
            return run_experiment(args)
        if args.command == "compare":
            from .compare import compare, comparison_table

            reference = resolve_run(args.output, args.reference)
            candidate = resolve_run(args.output, args.candidate)
            result = compare(candidate, reference, model_only=args.model_only)
            print(comparison_table(result))
            suffix = "-model-only" if args.model_only else ""
            save(candidate / "reports" / f"against-{run_id(reference)}{suffix}.json", result)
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
