"""Attach to campaign snapshots without taking ownership of the coordinator."""

import json
import shutil
import sys
from pathlib import Path

from PySide6.QtCore import QProcess, QSignalBlocker, QTimer
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QTreeWidgetItem,
    QVBoxLayout,
)

from tt_explorer.ui.controls import label
from tt_trace.artifacts import WORKSPACE
from tt_trace.campaigns import campaigns, resource_summary, store_path
from tt_trace.compilation import summary
from tt_trace.layout import managed_default
from tt_trace.patches import selection_label

from .dashboard import button, table


class CampaignDialog(QDialog):
    def __init__(self, page):
        super().__init__(page)
        self.page = page
        self.output = page.host.output.resolve()
        self.setWindowTitle("Benchmark campaigns")
        self.resize(1020, 710)
        layout = QVBoxLayout(self)
        header = QHBoxLayout()
        layout.addLayout(header)
        execution = QHBoxLayout()
        layout.addLayout(execution)
        self.isolated = QCheckBox("Isolated worktree")
        self.revision = QLineEdit()
        self.revision.setPlaceholderText("Trusted Git revision (default HEAD, clean checkout)")
        self.revision.setEnabled(False)
        self.isolated.toggled.connect(self.revision.setEnabled)
        self.isolated.setToolTip(
            "New benchmarks and campaigns use committed files only. Resume uses the saved revision."
        )
        self.launch_status = label("")
        self.process = None
        execution.addWidget(self.isolated)
        execution.addWidget(self.revision, 1)
        execution.addWidget(self.launch_status)
        self.choice = QComboBox()
        header.addWidget(self.choice, 1)
        self.dirty = QCheckBox("Allow dirty sources once")
        self.isolated.toggled.connect(self.dirty.setDisabled)
        self.isolated.toggled.connect(lambda _: self.dirty.setChecked(False))
        self.isolated.setChecked(managed_default(WORKSPACE))
        header.addWidget(self.dirty)
        button(header, "New benchmark…", lambda: self.action("benchmark"))
        button(header, "Custom campaign…", lambda: self.action("run"))
        button(header, "Preview cache…", lambda: self.action("cache"))
        self.summary = label("")
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        self.resources = label("")
        self.resources.setWordWrap(True)
        self.resources.hide()
        layout.addWidget(self.resources)
        self.bar = QProgressBar()
        layout.addWidget(self.bar)
        self.stages = table(["Stage", "Status", "Captures", "Workers", "Suite"])
        layout.addWidget(self.stages, 2)
        self.workers = table(
            [
                "Variant",
                "Status",
                "Elapsed (s)",
                "Peak RSS / reserved (GiB)",
                "Activity / compilation",
            ]
        )
        self.workers.setColumnWidth(0, 320)
        self.workers.setColumnWidth(3, 180)
        layout.addWidget(self.workers, 2)
        self.logs = QPlainTextEdit()
        self.logs.setReadOnly(True)
        self.logs.setPlaceholderText("Campaign events")
        layout.addWidget(self.logs, 1)
        actions = QHBoxLayout()
        layout.addLayout(actions)
        self.actions = {}
        for key, title in (
            ("pause", "Pause"),
            ("resume", "Resume"),
            ("retry", "Retry failed"),
            ("cancel", "Cancel"),
            ("open", "Open suite"),
            ("report", "Compare…"),
            ("export", "Export…"),
        ):
            self.actions[key] = button(actions, title, lambda _, k=key: self.action(k))
        actions.addStretch()
        button(actions, "Close", self.accept)
        self.choice.currentIndexChanged.connect(self.refresh)
        self.stages.itemDoubleClicked.connect(lambda *_: self.action("open"))
        self.stages.currentItemChanged.connect(self.show_workers)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(1200)
        self.refresh()

    def refresh(self, *_, selected=None):
        key = selected or self.choice.currentData()
        previous = self.stages.currentItem()
        keep = (
            previous.text(0) if previous and getattr(self, "state", {}).get("id") == key else None
        )
        entries = {c["id"]: c for c in campaigns(self.output)}
        with QSignalBlocker(self.choice):
            self.choice.clear()
            for name, state in entries.items():
                self.choice.addItem(f"{state['name']} · {name} · {state['status']}", name)
            self.choice.setCurrentIndex(max(0, self.choice.findData(key)))
        self.state = entries.get(self.choice.currentData(), {})
        self.stages.clear()
        self.workers.clear()
        self.logs.clear()
        for a in self.actions.values():
            a.setEnabled(False)
        if not self.state:
            self.summary.setText("Choose a benchmark tier or load a custom campaign JSON file.")
            self.bar.setValue(0)
            return
        state = self.state
        eta = state.get("eta_seconds")
        disk = shutil.disk_usage(self.output).free / 2**30
        self.summary.setText(
            f"{state['status']} · {disk:.1f} GiB free · ETA {str(eta) + ' s' if eta is not None else 'unknown'}  {state.get('reason') or ''} "
            + " ".join(state.get("archive_suggestions", []))
        )
        if isolation := state.get("isolation"):
            self.summary.setText(f"Isolated · {isolation['commit'][:12]} · {self.summary.text()}")
        self.bar.setRange(0, len(state["stages"]))
        self.bar.setValue(sum(s["status"] == "completed" for s in state["stages"]))
        focus = None
        for s in state["stages"]:
            done = sum(
                m.get("status") in ("passed", "mismatch", "failed", "cancelled")
                for m in s.get("models", {}).values()
            )
            item = QTreeWidgetItem(
                [
                    s["id"],
                    s["status"],
                    f"{done} / {s['profiles']}",
                    str(s.get("workers", "—")),
                    s.get("suite", ""),
                ]
            )
            self.stages.addTopLevelItem(item)
            if kinds := s.get("patch_categories"):
                item.setToolTip(4, selection_label(kinds))
            if s.get("shortlist"):
                item.setToolTip(
                    0,
                    "Screen → full trace\n"
                    + "\n".join(
                        f"{r['key']}: {r['screen_rank']} → {r['full_rank']}" for r in s["shortlist"]
                    ),
                )
            if s["id"] == (keep or state.get("current")):
                focus = item
        self.stages.setCurrentItem(focus or self.stages.topLevelItem(0))
        live = state["status"] in ("running", "waiting", "pausing")
        paused = state["status"] in ("paused", "interrupted", "queued")
        for name in ("resume", "retry"):
            self.actions[name].setEnabled(paused)
        self.actions["pause"].setEnabled(live)
        self.actions["cancel"].setEnabled(live or paused)
        self.actions["export"].setEnabled(not live)
        self.actions["report"].setEnabled(not live and bool(state.get("tier")))
        file = self.output / "campaigns" / state["id"] / "events.jsonl"
        if file.is_file() and not file.is_symlink():
            with file.open("rb") as stream:
                stream.seek(max(0, file.stat().st_size - 8192))
                self.logs.setPlainText(stream.read().decode(errors="replace"))
            self.logs.verticalScrollBar().setValue(self.logs.verticalScrollBar().maximum())

    def show_workers(self, item, *_):
        self.workers.clear()
        self.resources.hide()
        self.actions["open"].setEnabled(bool(item and item.text(4)))
        if item:
            stage = self.state["stages"][self.stages.indexOfTopLevelItem(item)]
            if sample := stage.get("resources"):
                self.resources.setText(resource_summary(sample))
                self.resources.show()
            for key, m in stage.get("models", {}).items():
                peak = m.get("peak_host_rss_bytes")
                reserved = m.get("reservation_gib")
                memory = f"{peak / 2**30:.2f}" if peak else "—"
                memory += f" / {reserved:.2f}" if reserved else " / —"
                self.workers.addTopLevelItem(
                    QTreeWidgetItem(
                        [
                            key,
                            m.get("status", ""),
                            str(m.get("elapsed_s", "")),
                            memory,
                            m.get("error")
                            or m.get("message")
                            or (
                                summary(m["compilation"])
                                if m.get("compilation")
                                else m.get("stage", "")
                            ),
                        ]
                    )
                )

    def invoke(self, args, done):
        """Keep the UI responsive during workspace sync or lock contention."""
        if self.process is not None:
            raise ValueError("A workspace request is already pending")
        if getattr(sys, "frozen", False):
            raise ValueError("Use the source installation of Trace Explorer for isolation")
        message = "Validating revision…" if "validate" in args else "Starting campaign…"
        self.launch_status.setText("Inspecting compiler cache…" if args[0] == "cache" else message)
        process = self.process = QProcess(self)

        def finish(code):
            if self.process is not process:
                return
            self.process = None
            self.launch_status.clear()
            process.deleteLater()
            try:
                if code:
                    message = bytes(process.readAllStandardError()).decode(errors="replace")
                    raise ValueError(message[-1500:] or process.errorString())
                done(json.loads(bytes(process.readAllStandardOutput())))
            except (ValueError, TypeError, KeyError, OSError, RuntimeError) as exc:
                QMessageBox.warning(
                    self, "Compiler cache" if args[0] == "cache" else "Isolated campaign", str(exc)
                )

        process.finished.connect(lambda code, _: finish(code))
        process.errorOccurred.connect(
            lambda error: finish(1) if error == QProcess.ProcessError.FailedToStart else None
        )
        process.start(
            sys.executable, ["-m", "profiler", "--output", str(self.output), *args, "--json"]
        )

    def launch_isolated(self, command, args):
        from profiler.tiers import describe

        revision = self.revision.text().strip()

        def confirm(result):
            sha = result["isolation"]["commit"]
            if command == "benchmark":
                preview = describe(result)
            else:
                preview = "\n".join(
                    f"{key}: {count} captures · "
                    + (", ".join(result["patches"].get(key, [])) or "standard")
                    for key, count in result["stages"].items()
                )
                preview += f"\nIsolated worktree · {sha}"
            patched_full = command == "benchmark" and result["tier"] == "full" and "--patch" in args
            prompt = (
                "Approve Full with XLA patches after reviewing ResNet-18?"
                if patched_full
                else "Run in the background?"
            )
            box = QMessageBox(self)
            box.setWindowTitle("Confirm isolated campaign")
            box.setText(prompt)
            box.setInformativeText(f"bench @ {sha}\n{self.output}\nCommitted files only.")
            box.setDetailedText(preview)
            box.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
            box.setDefaultButton(QMessageBox.StandardButton.No)
            if box.exec() == QMessageBox.StandardButton.Yes:
                run = [command, "run", *args, "--isolated", "--revision", sha, "--background"]
                if patched_full:
                    run.append("--approve-full")
                self.invoke(run, lambda state: self.refresh(selected=state["id"]))

        validate = [command, "validate", *args, "--isolated"]
        if revision:
            validate.extend(["--revision", revision])
        self.invoke(validate, confirm)

    def preview_cache(self):
        stack, accepted = QInputDialog.getItem(
            self, "Compiler cache", "TT-XLA stack", ["reference", "aligned"], 0, False
        )
        if not accepted:
            return
        args = ["cache", "--stack", stack]
        if self.isolated.isChecked():
            args.append("--isolated")
            if revision := self.revision.text().strip():
                args.extend(["--revision", revision])
        else:
            args.append("--local")

        def show(rows):
            box = QMessageBox(self)
            box.setWindowTitle(f"Compiler cache · {stack}")
            size = sum(r["bytes"] for r in rows if r["action"] == "eligible")
            box.setText(f"{size / 2**30:.2f} GiB eligible after seven idle days. No files removed.")
            if rows:
                box.setDetailedText(
                    "\n".join(
                        f"{r['key']} · {r['action']} · {r.get('reason') or str(r['bytes']) + ' bytes'}"
                        for r in rows
                    )
                )
            box.exec()

        self.invoke(args, show)

    def action(self, name):
        try:
            if name == "cache":
                return self.preview_cache()
            if name == "open":
                path = store_path(self.output, "suites", self.stages.currentItem().text(4))
                self.accept()
                self.page.host.show_runs(path)
                return
            from profiler.campaign import create, freeze, validate
            from profiler.campaign_cli import launch, request
            from profiler.campaign_runner import export

            dirty = self.dirty.isEnabled() and self.dirty.isChecked()
            if name == "benchmark":
                from .tiers import BenchmarkDialog

                dialog = BenchmarkDialog(self)
                if not dialog.exec():
                    return
                if dialog.isolated:
                    self.launch_isolated("benchmark", dialog.arguments())
                    return
                folder = freeze(*dialog.plan, self.output, allow_dirty=dirty)
            elif name == "run":
                file, _ = QFileDialog.getOpenFileName(
                    self, "Choose campaign", "", "Campaign (*.json)"
                )
                if not file:
                    return
                if self.isolated.isChecked():
                    self.launch_isolated("campaign", [file])
                    return
                spec, stages = validate(file, self.output)
                from profiler.patches import read_series

                lines = []
                for key, value in stages.items():
                    kinds = {}
                    if value.get("performance_patches"):
                        read_series(value, self.output, kinds=kinds)
                    labels = selection_label(kinds)
                    lines.append(
                        f"{key}: {len(value['profiles'])} trials · {labels or 'Standard build'}"
                    )
                from profiler.workspace import destination

                preview = "\n".join([destination(self.output), *lines])
                if (
                    QMessageBox.question(
                        self,
                        spec["name"],
                        f"Run this trusted campaign in the background?\n{preview}",
                    )
                    != QMessageBox.StandardButton.Yes
                ):
                    return
                folder = create(file, self.output, allow_dirty=dirty)
            else:
                folder = store_path(self.output, "campaigns", self.choice.currentData())
            if name == "report":
                from .tiers import BenchmarkReport

                BenchmarkReport(self, folder).exec()
            elif name == "export":
                path, _ = QFileDialog.getSaveFileName(
                    self, "Export campaign", f"{folder.name}.zip", "ZIP (*.zip)"
                )
                if path:
                    export(folder, Path(path))
            elif name in ("pause", "cancel"):
                if (
                    name == "cancel"
                    and QMessageBox.question(
                        self, "Cancel campaign", "Stop all active and queued captures?"
                    )
                    != QMessageBox.StandardButton.Yes
                ):
                    return
                request(folder, name)
            else:
                self.dirty.setChecked(False)
                if self.state.get("isolation") and name in ("resume", "retry"):
                    args = ["campaign", "resume", folder.name, "--background"]
                    if name == "retry":
                        args.append("--retry-failed")
                    self.invoke(args, lambda state: self.refresh(selected=state["id"]))
                    return
                launch(folder, allow_dirty=dirty, retry=name == "retry")
            self.refresh(selected=folder.name)
        except (ImportError, OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            QMessageBox.warning(self, "Campaign", str(exc))
