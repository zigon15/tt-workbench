"""Cancellable host processes for builds, reference generation and reporting."""

import os
import signal
import subprocess

from tt_trace.artifacts import WORKSPACE

from .events import Progress


def run_stage(folder, command, message, notify, cancelled, env=None, *, log_name="build"):
    if cancelled():
        raise KeyboardInterrupt
    notify(Progress(message))
    log = folder / "logs" / f"{log_name}.log"
    with log.open("a") as stream:
        print(message, file=stream, flush=True)
        with subprocess.Popen(
            command,
            env=env,
            cwd=WORKSPACE,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        ) as proc:
            try:
                while proc.poll() is None:
                    if cancelled():
                        raise KeyboardInterrupt
                    try:
                        proc.wait(timeout=0.25)
                    except subprocess.TimeoutExpired:
                        continue
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGTERM)
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
    if proc.returncode:
        raise RuntimeError(f"{message} failed ({proc.returncode}); see {log}")
