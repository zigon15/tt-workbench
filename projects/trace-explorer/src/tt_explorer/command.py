"""Command-line interface for desktop viewing and headless exports."""

import argparse
import math
import re
from pathlib import Path

from tt_topology import Link
from tt_trace.artifacts import DEFAULT_RUNS, resolve_run, resolve_suite, saved_suite
from tt_trace.traffic import DEFAULT_CAPACITY


def positive(value):
    if int(value) < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return int(value)


def capacity(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("link capacity must be finite and positive")
    return number


def link_arg(value):
    match = re.fullmatch(r"([01]):(\d+),(\d+):(\d+),(\d+)", value)
    if not match:
        raise argparse.ArgumentTypeError("use NOC:X,Y:X,Y, e.g. 1:0,10:0,9")
    noc, x, y, dx, dy = map(int, match.groups())
    return Link(noc, (x, y), (dx, dy))


def add_arguments(view):
    view.add_argument(
        "run_id", nargs="?", help="run or suite ID or directory (default: Runs dashboard)"
    )
    view.add_argument("--step", type=int, help="initial training step, starting at zero")
    view.add_argument("--phase", choices=["forward", "backward"])
    view.add_argument("--module", help="initial layer, e.g. conv1")
    view.add_argument(
        "--view", choices=["path", "chip", "graph", "source", "checks", "performance"]
    )
    view.add_argument("--clock-mhz", type=positive, help="assumed MHz for estimating NoC GB/s")
    view.add_argument(
        "--link-capacity",
        type=capacity,
        default=DEFAULT_CAPACITY,
        metavar="B/TICK",
        help="modeled capacity per directed NoC link (default: %(default)s B/tick)",
    )
    view.add_argument(
        "--link",
        type=link_arg,
        metavar="NOC:X,Y:X,Y",
        help="pin one directed hop in the chip view, e.g. 1:0,10:0,9",
    )
    action = view.add_mutually_exclusive_group()
    action.add_argument("--screenshot", type=Path, metavar="PNG", help="render the view and exit")
    action.add_argument(
        "--export", type=Path, metavar="ZIP", help="export optimization statistics and exit"
    )


def open_run(args):
    path = None
    if args.run_id:
        if (Path(args.run_id) / "suite.json").is_file() or (
            Path(args.run_id).name == args.run_id
            and (saved_suite(args.output, args.run_id) / "suite.json").is_file()
        ):
            path = resolve_suite(args.output, args.run_id)
            if args.view or args.link or args.step is not None or args.phase or args.module:
                raise ValueError("Choose an individual capture for trace filters")
            if args.export:
                from tt_explorer.analysis.history import read_entry
                from tt_explorer.exports.history import export_history

                entry = read_entry(path)
                base = entry.meta.get("baseline")
                baseline = None
                # A moved archive can outlive its original baseline. Only follow
                # sibling IDs in registered stores, never paths supplied by a manifest.
                if isinstance(base, str) and base and Path(base).name == base and base != "..":
                    sibling = saved_suite(path.parent.parent, base)
                    if sibling.resolve() == sibling and (sibling / "suite.json").is_file():
                        baseline = read_entry(sibling)
                export_history([entry], args.export, baseline)
                return 0
        else:
            path = resolve_run(args.output, args.run_id)
    if args.export:
        from tt_explorer.analysis.data import Run, run_choices
        from tt_explorer.exports.performance import export_run

        if args.link:
            raise ValueError("--link only applies to the chip view")
        if not path:
            path = next((p for p, _ in run_choices(args.output)), None)
        if not path:
            raise ValueError("No runs found")
        run = Run(path, link_capacity=args.link_capacity)
        indices = run.matching(args.step, args.phase, args.module)
        if not indices and (args.step is not None or args.phase or args.module):
            raise ValueError("No matching operations to export")
        export_run(run, args.export, indices, args.clock_mhz)
        print(f"Exported {len(indices)} calls to {args.export}")
        return 0

    from tt_explorer.window import launch

    return launch(
        args.output,
        path,
        step=args.step,
        phase=args.phase,
        module=args.module,
        view=args.view,
        clock=args.clock_mhz,
        link_capacity=args.link_capacity,
        link=args.link,
        screenshot=args.screenshot,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description="Trace Explorer for saved profiling runs")
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_RUNS, help="run store (default: %(default)s)"
    )
    add_arguments(parser)
    try:
        return open_run(parser.parse_args(argv))
    except (ValueError, OSError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
