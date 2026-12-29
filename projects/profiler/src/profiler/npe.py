"""Install and run a pinned TT-NPE independently of the compiler stacks."""

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

from tt_trace.artifacts import OUTPUT, resolve_run
from tt_trace.npe import BUILD, CACHE, PREFIX, RESOLUTIONS, REVISION, ROUTING_PATCH, check

from .build import build_lock


def setup():
    waiting = False

    def wait():
        nonlocal waiting
        if not waiting:
            print("Waiting for the Workbench build lock…", file=sys.stderr, flush=True)
            waiting = True

    with build_lock(True, wait):
        if PREFIX.exists():
            check()
            return
        root = OUTPUT / "build/tt-npe" / BUILD
        root.mkdir(parents=True, exist_ok=True)
        source = root / "source"
        jobs = (
            os.environ.get("JOBS")
            or subprocess.check_output(["nproc", "--ignore=2"], text=True).strip()
        )

        def run(*command):
            subprocess.run(command, cwd=root, check=True, env=dict(os.environ, JOBS=jobs))

        if not (source / ".git").exists():
            run("git", "init", "-q", source)
        git = ("git", "-C", source)
        if not (source / "CMakeLists.txt").exists():
            run(*git, "fetch", "--depth=1", "https://github.com/tenstorrent/tt-npe.git", REVISION)
            run(*git, "checkout", "-q", "--detach", REVISION)
        if subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip() != REVISION:
            raise ValueError(f"Unexpected TT-NPE checkout at {source}")
        run(*git, "diff", "--exit-code", "HEAD")
        patch = Path(__file__).with_name("npe-multicast.patch")
        if sha256(patch.read_bytes()).hexdigest() != ROUTING_PATCH:
            raise ValueError("Unexpected TT-NPE routing patch")
        # Stage just the corrected translation unit in a private source tree.
        # Restore it even if configuration or compilation is interrupted.
        run(*git, "apply", "--whitespace=error", patch)
        try:
            compile_estimator(run, source, jobs)
        finally:
            run(*git, "apply", "--reverse", patch)


def compile_estimator(run, source, jobs):
    run(
        "cmake",
        "-S",
        source,
        "-B",
        "build",
        "-G",
        "Ninja",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DCMAKE_POLICY_VERSION_MINIMUM=3.5",
        "-DENABLE_LIBCXX=OFF",
        "-DBUILD_SHARED_LIBS=OFF",
        "-DCMAKE_POSITION_INDEPENDENT_CODE=ON",
        f"-DCMAKE_C_COMPILER={os.environ.get('CC', 'gcc')}",
        f"-DCMAKE_CXX_COMPILER={os.environ.get('CXX', 'g++')}",
        f"-DPython_EXECUTABLE={sys.executable}",
    )
    run("cmake", "--build", "build", "--target", "tt_npe_pybind", "-j", jobs)
    PREFIX.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=PREFIX.parent) as tmp:
        stage = Path(tmp) / "install"
        run("cmake", "--install", "build/tt_npe", "--prefix", stage)
        check(stage)
        stage.rename(PREFIX)


def add_commands(subs):
    p = subs.add_parser("npe", help="simulate saved Blackhole NoC traces offline")
    actions = p.add_subparsers(dest="action", required=True)
    actions.add_parser("setup", help="build the optional pinned TT-NPE toolchain")
    actions.add_parser("status", help="check the local TT-NPE installation").add_argument(
        "--json", action="store_true"
    )
    for action, description in (
        ("simulate", "estimate NoC traffic and cache validated timelines"),
        ("report", "check cached timelines without running TT-NPE"),
    ):
        sub = actions.add_parser(action, help=description)
        sub.add_argument("capture", help="capture ID or path; default scope is all dispatches")
        sub.add_argument("--output", type=Path, default=argparse.SUPPRESS)
        sub.add_argument("--step", type=int, help="limit to this recorded step")
        sub.add_argument("--dispatch", type=int, help="limit to this dispatch ID")
        sub.add_argument(
            "--cycles",
            type=int,
            choices=RESOLUTIONS,
            default=32,
            help="cycles per simulated timestep (default: 32; 1 is experimental)",
        )
        sub.add_argument("--json", action="store_true")
        if action == "simulate":
            sub.add_argument("--background", action="store_true", help="print PID and progress log")


def _launch(args, run):
    check()
    command = [
        sys.executable,
        "-u",
        "-m",
        "profiler",
        "npe",
        "simulate",
        run,
        "--cycles",
        str(args.cycles),
    ]
    for flag, value in (("--step", args.step), ("--dispatch", args.dispatch)):
        if value is not None:
            command.extend([flag, str(value)])
    jobs = CACHE / "jobs"
    jobs.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=jobs, suffix=".log", delete=False) as log:
        proc = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    if args.json:
        print(json.dumps({"pid": proc.pid, "log": log.name}))
    else:
        print(f"TT-NPE PID {proc.pid} · {log.name} · cancel with kill -TERM {proc.pid}")
    return 0


def _analyse(args):
    from tt_trace.npe.simulation import analyse

    run = resolve_run(args.output, args.capture)
    if getattr(args, "background", False):
        return _launch(args, run)
    simulate = args.action == "simulate"
    stop = threading.Event()
    previous = signal.signal(signal.SIGTERM, lambda *_: stop.set())
    try:
        report = analyse(
            run,
            step=args.step,
            dispatch=args.dispatch,
            cycles=args.cycles,
            simulate=simulate,
            cancelled=stop.is_set,
            progress=lambda message: (
                print(message, file=sys.stderr, flush=True) if simulate else None
            ),
        )
    finally:
        signal.signal(signal.SIGTERM, previous)
    if args.json:
        print(json.dumps(report, allow_nan=False))
    else:
        unit = "cycle" if args.cycles == 1 else "cycles"
        print(f"{report['run_id']} · TT-NPE estimates · {args.cycles} {unit}/timestep")
        for row in report["dispatches"]:
            label = f"Step {row['step']} #{row['dispatch_id']}"
            if "error" in row:
                print(f"{label}: {row['error']}")
                continue
            if "recorded_only" in row:
                kind = "CB events" if row["recorded_only"] == "cb" else "kernel markers"
                print(f"{label}: Recorded {kind} · no NoC commands · {row['end_cycle']:,} ticks")
                continue
            source = "cached" if row["cached"] else "simulated"
            print(
                f"{label}: {row['transfers']} transfers · {row['payload_bytes']:,} B · "
                f"{row['matched_routes']} matched routes · last completion at cycle "
                f"{row['end_cycle']:,} · {source}"
            )
        print(
            f"{report['completed']}/{report['selected']} validated timelines · "
            f"{report['recorded_only']} recorded only · "
            f"{report['cached']} cached · {report['validated_transfers']:,} transfers · "
            f"{report['validated_bytes']:,} B"
        )
    return 0 if report["completed"] + report["recorded_only"] == report["selected"] else 2


def dispatch(args):
    try:
        if args.action in ("simulate", "report"):
            return _analyse(args)
        if args.action == "setup":
            setup()
        check()
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"TT-NPE {args.action} failed: {exc}") from exc
    result = {
        "revision": REVISION,
        "routing_patch": ROUTING_PATCH,
        "prefix": str(PREFIX),
        "cache": str(CACHE),
    }
    print(json.dumps(result) if getattr(args, "json", False) else f"TT-NPE ready: {PREFIX}")
    return 0
