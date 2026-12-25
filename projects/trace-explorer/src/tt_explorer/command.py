"""Shared viewer options and standalone desktop entry point."""

import argparse
import re
from pathlib import Path

from tt_topology import Link
from tt_trace.artifacts import DEFAULT_RUNS, resolve_run


def positive(value):
    if int(value) < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return int(value)


def link_arg(value):
    match = re.fullmatch(r"([01]):(\d+),(\d+):(\d+),(\d+)", value)
    if not match:
        raise argparse.ArgumentTypeError("use NOC:X,Y:X,Y, e.g. 1:0,10:0,9")
    noc, x, y, dx, dy = map(int, match.groups())
    return Link(noc, (x, y), (dx, dy))


def add_arguments(view):
    view.add_argument("run_id", nargs="?", help="run ID or directory (default: latest)")
    view.add_argument("--step", type=int, help="initial training step, starting at zero")
    view.add_argument("--phase", choices=["forward", "backward"])
    view.add_argument("--module", help="initial layer, e.g. conv1")
    view.add_argument("--view", choices=["path", "chip", "graph", "source", "checks"])
    view.add_argument("--clock-mhz", type=positive, help="assumed MHz for estimating NoC GB/s")
    view.add_argument(
        "--link",
        type=link_arg,
        metavar="NOC:X,Y:X,Y",
        help="pin one directed hop in the chip view, e.g. 1:0,10:0,9",
    )
    view.add_argument("--screenshot", type=Path, metavar="PNG", help="render the view and exit")


def open_run(args):
    from tt_explorer.window import launch

    path = resolve_run(args.output, args.run_id) if args.run_id else None
    return launch(
        args.output,
        path,
        step=args.step,
        phase=args.phase,
        module=args.module,
        view=args.view,
        clock=args.clock_mhz,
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
