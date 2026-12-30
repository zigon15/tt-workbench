"""Stream the pinned profiler's JSON events to the desktop capture thread."""

import json
import subprocess
from pathlib import Path
from tempfile import TemporaryFile
from threading import Event, Thread

from tt_trace.artifacts import SuiteRerun
from tt_trace.history import suggested_purpose

from . import events, workspace


def decode(line):
    fields = json.loads(line)
    kind = fields.pop("event")
    types = (
        events.Progress,
        events.Activity,
        events.Resources,
        events.Failure,
        events.Preparing,
        events.RunStarted,
        events.SuiteStarted,
        events.ModelStatus,
        events.Report,
        events.SuiteReport,
    )
    for key in ("path", "rerun_path"):
        if key in fields:
            fields[key] = Path(fields[key])
    if kind == "suite":
        fields["models"] = tuple(fields["models"])
    if kind == "activity":
        fields.setdefault("peak_host_rss_bytes", None)
    if kind == "report":
        fields.setdefault("training_quality", None)
    return {cls.event: cls for cls in types}[kind](**fields)


def run_managed(
    request,
    output,
    notify,
    cancelled,
    *,
    dirty=False,
    revision=None,
    snapshot=None,
    experimental=False,
    purpose=None,
    investigation=None,
):
    """Transport settings only. The snapshot validates and executes them."""
    if isinstance(request, SuiteRerun):
        args = ["suite", "--rerun", request.suite_id, "--models", *request.models]
        if not (dirty or revision or snapshot):
            snapshot = workspace.suite_snapshot(output, request.suite_id)
    else:
        args = ["suite" if "profiles" in request else "run", "--config", "-"]
        if purpose is None:
            purpose = suggested_purpose(
                request.get("profiles", [request]),
                experimental=experimental or dirty or output.name == "experiments",
                patched=bool(request.get("patches") or request.get("performance_patches")),
            )
        experimental = (
            experimental or purpose == "candidate" or workspace.candidate_selection(request)
        )
    if purpose:
        args.extend(["--purpose", purpose])
    if investigation:
        args.extend(["--investigation", investigation])
    output = workspace.store_for(output, experimental or dirty)

    def stream(command, **options):
        with TemporaryFile(mode="w+") as config, TemporaryFile(mode="w+") as errors:
            if not isinstance(request, SuiteRerun):
                json.dump(request, config, allow_nan=False, default=str)
                config.seek(0)
            with subprocess.Popen(
                command, **options, stdin=config, stdout=subprocess.PIPE, stderr=errors, text=True
            ) as proc:
                done = Event()
                suite = None
                result = None

                def cancel():
                    sent = set()
                    while not done.wait(0.2):
                        if cancelled():
                            proc.terminate()
                            return
                        if suite:
                            for name in suite.models:
                                if name not in sent and cancelled(name):
                                    folder = suite.rerun_path or suite.path
                                    if (
                                        folder.resolve().is_relative_to(output.resolve())
                                        and Path(name).name == name
                                    ):
                                        (folder / f"cancel-{name}").touch()
                                        sent.add(name)

                watcher = Thread(target=cancel, daemon=True)
                watcher.start()
                try:
                    for line in proc.stdout:
                        event = decode(line)
                        if isinstance(event, events.SuiteStarted):
                            suite = event
                            result = event.path
                        elif isinstance(event, events.Preparing):
                            result = event.path
                        notify(event)
                except BaseException:
                    proc.terminate()
                    raise
                finally:
                    done.set()
                    watcher.join()
                code = proc.wait()
                if cancelled():
                    return events.Result(result or output, 130)
                if result is None or code not in (0, 1, 2, 130):
                    errors.seek(0)
                    raise ValueError(errors.read().strip()[-1500:] or "Pinned capture failed")
                return events.Result(result, code)

    return workspace.Workspace().execute(
        [*args, "--json"],
        output,
        stream=stream,
        revision=revision,
        snapshot=snapshot,
        dirty=dirty,
        experimental=experimental,
    )
