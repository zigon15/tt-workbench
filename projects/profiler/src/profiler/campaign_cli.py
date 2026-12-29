"""Command and control for a foreground or detached campaign."""

import argparse
import json
import signal
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

from tt_trace.artifacts import save, suite_lock
from tt_trace.campaigns import (
    active,
    campaigns,
    read_campaign,
    resource_summary,
    status,
    store_path,
)
from tt_trace.patches import selection_label

from . import workspace
from .campaign import freeze, validate
from .campaign_runner import Runner, export


def add_commands(subs):
    command = subs.add_parser("campaign", help="run and monitor ordered benchmark suites")
    actions = command.add_subparsers(dest="action", required=True)
    for action in (
        "validate",
        "run",
        "list",
        "status",
        "watch",
        "pause",
        "resume",
        "cancel",
        "export",
    ):
        p = actions.add_parser(action)
        p.add_argument("--output", type=Path, default=argparse.SUPPRESS)
        p.add_argument("--json", action="store_true")
        if action in ("run", "validate"):
            workspace.options(p)
            p.add_argument("config", type=Path)
            if action == "validate":
                p.add_argument("--allow-dirty", action="store_true", default=argparse.SUPPRESS)
        elif action == "status":
            p.add_argument("id", nargs="?")
        elif action != "list":
            p.add_argument("id")
        if action in ("run", "resume"):
            p.add_argument("--background", action="store_true")
            p.add_argument("--allow-dirty", action="store_true", default=argparse.SUPPRESS)
        if action == "resume":
            p.add_argument("--retry-failed", action="store_true")
        if action == "export":
            p.add_argument("--destination", type=Path)


def request(folder, action):
    if action not in ("cancel", "pause"):
        raise ValueError("Unknown campaign action")
    if read_campaign(folder)["status"] in ("completed", "cancelled"):
        raise ValueError("Campaign is finished")
    (folder / action).touch()
    if not active(folder):
        with suite_lock(folder):
            state = read_campaign(folder)
            if state["status"] not in ("completed", "cancelled"):
                if action == "cancel":
                    for stage in state["stages"]:
                        if stage["status"] in ("running", "queued"):
                            stage["status"] = "cancelled"
                state.update(
                    status="paused" if action == "pause" else "cancelled", reason="User request"
                )
                save(folder / "campaign.json", state)


def launch(folder, *, allow_dirty=False, retry=False, background=True, resume=True):
    state = read_campaign(folder)
    if active(folder) or state["status"] in ("completed", "cancelled"):
        raise ValueError("Choose an inactive, unfinished campaign")
    if state.get("isolation") and not workspace.current():
        if allow_dirty:
            raise ValueError("Isolated campaigns require committed sources")
        command = ["campaign", "resume", folder.name]
        if background:
            command.append("--background")
        if retry:
            command.append("--retry-failed")
        return workspace.Workspace().execute(
            command, folder.parents[1], saved={**state["isolation"], "id": folder.name}
        )
    if state.get("isolation") != workspace.current():
        raise ValueError("Campaign workspace identity changed")
    if resume:
        (folder / "pause").unlink(missing_ok=True)
    if background:
        args = [
            sys.executable,
            "-m",
            "profiler",
            "--output",
            str(folder.parents[1]),
            "campaign",
            "resume",
            folder.name,
        ]
        if allow_dirty:
            args.append("--allow-dirty")
        if retry:
            args.append("--retry-failed")
        with (folder / "logs/runner.log").open("ab") as log:
            proc = subprocess.Popen(
                args,
                **workspace.child_options(),
                start_new_session=True,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        # Return only once the child owns the campaign or has already finished.
        while not active(folder):
            code = proc.poll()
            if code is not None:
                return code
            time.sleep(0.03)
        return 0
    runner = Runner(folder, allow_dirty=allow_dirty, retry=retry)
    handlers = {
        s: signal.signal(s, lambda *_: runner.cancel()) for s in (signal.SIGINT, signal.SIGTERM)
    }
    try:
        return runner.run()
    finally:
        for s, h in handlers.items():
            signal.signal(s, h)


def display(state, as_json):
    if as_json:
        print(json.dumps(state), flush=True)
        return
    eta = state.get("eta_seconds")
    print(
        f"{state['id']} · {state['status']} · {state.get('reason') or ''} · ETA {str(eta) + 's' if eta is not None else 'unknown'}"
    )
    if info := state.get("isolation"):
        print(f"  {workspace.label(info)}")
    for stage in state["stages"]:
        counts = stage.get("counts") or dict(
            Counter(m.get("status", "queued") for m in stage.get("models", {}).values())
        )
        labels = selection_label(stage.get("patch_categories", {}))
        selection = "  " + labels if labels else ""
        print(
            f"  {stage['id']}  {stage['status']}  {stage.get('suite', '')}  {counts}{selection}",
            flush=True,
        )
        if sample := stage.get("resources"):
            print("    " + resource_summary(sample), flush=True)
        for row in stage.get("shortlist", []):
            if row["screen_rank"] != row["full_rank"]:
                print(f"    {row['key']}: rank {row['screen_rank']} → {row['full_rank']}")
    for name in state.get("archive_suggestions", []):
        print(f"Review storage: tt-profile archive {name} --dry-run")


def dispatch(args):
    output, action = args.output.resolve(), args.action
    if action in ("run", "validate"):
        spec, previews = validate(args.config, output)
        if (
            args.local
            and action == "run"
            and any(p["backend"] == "ttsim" for data in previews.values() for p in data["profiles"])
        ):
            raise ValueError("TT campaigns require a frozen snapshot")
        output = workspace.selected_store(output, previews.values())
        print(workspace.destination(output), file=sys.stderr, flush=True)
    if action == "validate":
        counts = {k: len(v["profiles"]) for k, v in previews.items()}
        if args.json:
            if info := workspace.current():
                from .patches import read_series

                patches = {
                    key: read_series(data, output)[0]["sets"]
                    for key, data in previews.items()
                    if data.get("performance_patches")
                }
                print(json.dumps({"isolation": info, "stages": counts, "patches": patches}))
            else:
                print(json.dumps(counts))
        else:
            if info := workspace.current():
                print(workspace.label(info))
            print(f"Valid campaign · preview before selection: {counts}")
        return 0
    if action == "list" or (action == "status" and not args.id):
        entries = list(campaigns(output))
        if args.json:
            print(json.dumps(entries))
        else:
            for entry in entries:
                display(entry, False)
        return 0
    if action == "run":
        folder = freeze(spec, previews, output, allow_dirty=args.allow_dirty)
    else:
        folder = store_path(output, "campaigns", args.id)
    if action in ("pause", "cancel"):
        request(folder, action)
    elif action in ("run", "resume"):
        if not args.json:
            print("Campaign:", folder.name, flush=True)
        code = launch(
            folder,
            allow_dirty=args.allow_dirty,
            retry=getattr(args, "retry_failed", False),
            background=args.background,
            resume=action == "resume",
        )
        display(status(folder), args.json)
        return code
    elif action == "export":
        destination = args.destination or folder / "exports/campaign.zip"
        export(folder, destination)
        print(json.dumps({"export": str(destination)}) if args.json else destination)
        return 0
    elif action == "watch":
        while True:
            state = status(folder)
            display(state, args.json)
            if state["status"] not in ("running", "waiting", "pausing", "queued"):
                return 0
            time.sleep(1)
    display(status(folder), args.json)
    return 0
