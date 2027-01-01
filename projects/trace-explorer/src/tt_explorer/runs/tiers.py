"""Preview benchmark workloads with the same validation used by tt-profile."""

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QScrollArea,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from tt_explorer.profiling.help import XLA_MODE_HELP, XLA_MODE_HINTS, XLA_MODE_LABEL
from tt_explorer.profiling.patches import PatchPicker, fix_summary
from tt_trace.benchmarks import XLA_MODES
from tt_trace.campaigns import campaigns, share_frontend
from tt_trace.layout import read_stores

from .dashboard import button


class BenchmarkDialog(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        from profiler import tiers
        from profiler.optimizations import OPTIONS
        from profiler.patches import patch_catalog

        self.output = parent.output
        self.history = tiers.estimate_history(self.output)
        self.setWindowTitle("New benchmark")
        self.resize(830, 650)
        layout = QVBoxLayout(self)
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs)
        page = QWidget()
        self.tabs.addTab(page, "Workloads")
        main = QVBoxLayout(page)
        self.form = form = QFormLayout()
        main.addLayout(form)
        self.tier = QComboBox()
        self.tier.addItem("Focus · 3 models · TT-XLA", "focus")
        self.tier.addItem("Tune · 6 models · TT-XLA", "tune")
        self.tier.addItem("Full · 8 models · training and inference", "full")
        self.tier.setCurrentIndex(self.tier.findData(tiers.DEFAULT_TIER))
        form.addRow("Benchmark tier", self.tier)
        self.frontend = QComboBox()
        for frontend, label in tiers.FRONTEND_LABELS.items():
            self.frontend.addItem(label, frontend)
        self.frontend.setCurrentIndex(self.frontend.findData("both"))
        form.addRow("Full frontend", self.frontend)
        self.mode = QComboBox()
        for text, mode in (
            ("Tier default · training · forward + backward", "default"),
            ("Inference only", "inference"),
            ("Training only · forward + backward", "backward"),
            ("Training and separate inference", "both"),
        ):
            self.mode.addItem(text, mode)
        form.addRow("Coverage", self.mode)
        self.workers = QComboBox()
        self.workers.addItem(f"Auto · up to {tiers.DEFAULT_WORKERS}", "auto")
        for n in range(1, tiers.DEFAULT_WORKERS + 1):
            self.workers.addItem(str(n), n)
        self.workers.setCurrentIndex(self.workers.findData(tiers.DEFAULT_WORKERS))
        self.workers.setToolTip(
            "Maximum concurrent TT-XLA captures within the RAM budget. Choose 1 for host "
            "timings. Heavy training captures and TT-Crank run alone."
        )
        form.addRow("TT-XLA worker cap", self.workers)
        self.tt_mode = QComboBox()
        self.tt_mode.setAccessibleName(XLA_MODE_LABEL)
        self.tt_mode.setToolTip(XLA_MODE_HELP)
        for mode, title in XLA_MODES.items():
            self.tt_mode.addItem(title, mode)
        self.tt_mode.setCurrentIndex(self.tt_mode.findData(tiers.DEFAULT_TT_MODE))
        form.addRow(XLA_MODE_LABEL, self.tt_mode)
        self.xla_hint = QLabel()
        self.xla_hint.setWordWrap(True)
        form.addRow("", self.xla_hint)
        self.execution = QComboBox()
        self.execution.addItems(["eager", "regional", "compiled"])
        form.addRow("TT-Crank execution", self.execution)
        self.crank_level = QComboBox()
        self.crank_level.addItem("Compiler default (0)", None)
        for level in OPTIONS["optimization_level"].choices:
            self.crank_level.addItem(str(level), level)
        self.crank_level.setToolTip(
            "Compiled and regional only. Levels 1 and 2 use HiFi4 and FP32 accumulation."
        )
        form.addRow("TT-Crank optimization level", self.crank_level)
        self.sweep = QComboBox()
        self.sweep.addItem("Fixed settings")
        self.sweep.addItems(tiers.TIER_SWEEPS)
        form.addRow("Inference sweep", self.sweep)
        self.confirm = QComboBox()
        self.confirm.addItem("Automatic · confirm sweeps")
        self.confirm.addItem("Screen only", False)
        self.confirm.addItem("Screen and confirm", True)
        form.addRow("Inference timing", self.confirm)
        self.overlap = QCheckBox("Share workers across fixed TT-XLA stages")
        self.overlap.setToolTip(
            "Prioritise inference, fill spare capacity with training and run heavy training alone."
        )
        form.addRow("Scheduling", self.overlap)
        self.overlap.toggled.connect(self.refresh)
        self.async_reports = QCheckBox("Use a separate report worker")
        self.async_reports.setToolTip(
            "Release simulation slots during reporting. RAM stays reserved until publication."
        )
        form.addRow("Reporting", self.async_reports)
        self.async_reports.toggled.connect(self.refresh)
        self.preview = QPlainTextEdit()
        self.preview.setReadOnly(True)
        main.addWidget(self.preview, 1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        settings = QWidget()
        scroll.setWidget(settings)
        self.settings_tab = self.tabs.addTab(scroll, "Fixed XLA candidate")
        fields = QFormLayout(settings)
        self.options = {}
        for key, option in OPTIONS.items():
            box = QComboBox()
            default = tiers.XLA_DEFAULTS.get(key)
            box.addItem(f"Tier default · {default}" if default is not None else "Tier default")
            for value in option.choices:
                box.addItem(str(value), value)
            box.setToolTip(option.help)
            fields.addRow(option.label, box)
            self.options[key] = box
        catalog = patch_catalog()
        self.execution.setToolTip(
            "TT-Crank standard fixes:\n" + fix_summary(catalog["fix_sets"]["crank"])
        )
        self.patches = PatchPicker(
            self.output,
            catalog["performance_patches"],
            catalog["candidate_patches"],
            fix_sets=catalog["fix_sets"],
            compatibility=catalog["patch_compatibility"],
            precision=catalog["precision_patches"],
        )
        self.patches.populate({})
        self.patches_tab = self.tabs.addTab(self.patches, "XLA patches")
        self.crank_patches = PatchPicker(
            self.output,
            catalog["performance_patches"],
            catalog["candidate_patches"],
            fix_sets=catalog["fix_sets"],
            compatibility=catalog["patch_compatibility"],
            precision=catalog["precision_patches"],
        )
        self.crank_patches.populate({})
        self.crank_tab = self.tabs.addTab(self.crank_patches, "Crank patches")
        actions = QHBoxLayout()
        layout.addLayout(actions)
        actions.addStretch()
        button(actions, "Cancel", self.reject)
        self.run = button(actions, "Validate snapshot…", self.accept)
        for box in (
            self.tier,
            self.frontend,
            self.mode,
            self.workers,
            self.tt_mode,
            self.execution,
            self.crank_level,
            self.sweep,
            self.confirm,
            *self.options.values(),
        ):
            box.currentIndexChanged.connect(self.refresh)
        self.patches.changed.connect(self.refresh)
        self.crank_patches.changed.connect(self.refresh)
        self.refresh()

    def refresh(self):
        from profiler import tiers

        tier = self.tier.currentData()
        self.form.setRowVisible(self.frontend, tier == "full")
        frontend = self.frontend.currentData() if tier == "full" else "xla"
        xla = frontend != "crank"
        self.tabs.setTabEnabled(self.settings_tab, xla)
        self.tabs.setTabEnabled(self.patches_tab, xla)
        self.tabs.setTabEnabled(self.crank_tab, frontend != "xla")
        self.workers.setEnabled(xla)
        self.xla_hint.setVisible(xla)
        self.form.setRowVisible(self.mode, tier != "full")
        mode = "both" if tier == "full" else self.mode.currentData()
        search = tier != "full" and mode in ("inference", "both")
        self.execution.setEnabled(frontend != "xla")
        self.crank_level.setEnabled(frontend != "xla" and self.execution.currentText() != "eager")
        self.sweep.setEnabled(search)
        self.confirm.setEnabled(search)
        sweep = self.sweep.currentText() if search and self.sweep.currentIndex() else None
        self.overlap.setEnabled(
            xla
            and self.workers.currentData() != 1
            and not sweep
            and not (search and self.confirm.currentData())
        )
        self.async_reports.setEnabled(self.overlap.isEnabled() and self.overlap.isChecked())
        self.tt_mode.setEnabled(xla and (sweep != "executor" or self.mode.currentData() == "both"))
        hint = XLA_MODE_HINTS[self.tt_mode.currentData()]
        if sweep == "executor":
            hint = "The executor sweep tests both modes for inference."
            if self.mode.currentData() == "both":
                hint += " The selected mode applies to training."
        self.xla_hint.setText(hint)
        self.patches.set_frontend("xla")
        self.crank_patches.set_frontend("crank")
        try:
            self.request = {
                "tier": tier,
                "frontend": frontend,
                "mode": mode,
                "overlap": self.overlap.isEnabled() and self.overlap.isChecked(),
                "async_reports": self.async_reports.isEnabled() and self.async_reports.isChecked(),
                "workers": self.workers.currentData() if xla else None,
                "tt_mode": self.tt_mode.currentData() if xla else None,
                "sweep": sweep,
                "confirm": self.confirm.currentData() if search else None,
                "crank_execution": self.execution.currentText() if frontend != "xla" else None,
                "crank_optimization_level": self.crank_level.currentData()
                if self.crank_level.isEnabled()
                else None,
                "patches": self.patches.configuration().get("performance_patches", [])
                if xla
                else [],
                "crank_patches": self.crank_patches.configuration().get("performance_patches", [])
                if frontend != "xla"
                else [],
                "settings": {
                    k: box.currentData()
                    for k, box in self.options.items()
                    if xla and box.currentIndex()
                },
            }
            self.plan = tiers.plan(self.output, **self.request)
            self.projected = tiers.preview(self.output, *self.plan, history=self.history)
            prefix = "Local preview. Review the pinned plan before launch.\n"
            self.preview.setPlainText(prefix + tiers.describe(self.projected))
            self.run.setEnabled(True)
        except (OSError, KeyError, ValueError, TypeError) as exc:
            self.preview.setPlainText(str(exc))
            self.run.setEnabled(False)

    def arguments(self):
        """Forward the selection, so the pinned profiler builds its own plan."""
        request = self.request
        args = [request["tier"]]
        if request["overlap"]:
            args.append("--overlap")
        if request["async_reports"]:
            args.append("--async-reports")
        modes = {
            "both": "--include-inference",
            "backward": "--backward-only",
            "inference": "--inference-only",
        }
        if request["mode"] in modes:
            args.append(modes[request["mode"]])
        for key in (
            "frontend",
            "workers",
            "tt_mode",
            "crank_execution",
            "crank_optimization_level",
            "sweep",
        ):
            if request[key] is not None:
                flag = "compiler-sweep" if key == "sweep" else key.replace("_", "-")
                args.extend(["--" + flag, str(request[key])])
        if request["confirm"] is not None:
            args.append("--confirm" if request["confirm"] else "--screen")
        for patch in request["patches"]:
            args.extend(["--patch", patch])
        for patch in request["crank_patches"]:
            args.extend(["--crank-patch", patch])
        for name, value in request["settings"].items():
            flag = name.replace("_", "-")
            if isinstance(value, bool):
                args.append(("--" if value else "--no-") + flag)
            else:
                args.extend(["--" + flag, str(value)])
        return args


class BenchmarkReport(QDialog):
    def __init__(self, parent, folder):
        super().__init__(parent)
        self.folder = folder
        self.setWindowTitle("Benchmark comparisons")
        self.resize(980, 620)
        layout = QVBoxLayout(self)
        self.baseline = QComboBox()
        self.baseline.addItem("Controls within this benchmark")
        for state in (c for root in read_stores(parent.output) for c in campaigns(root)):
            if (
                state.get("tier") == parent.state["tier"]
                and share_frontend(state, parent.state)
                and state["status"] == "completed"
                and state["id"] != folder.name
            ):
                self.baseline.addItem(f"Baseline · {state['id']}", state["id"])
        layout.addWidget(self.baseline)
        self.text = QPlainTextEdit()
        self.text.setReadOnly(True)
        layout.addWidget(self.text)
        self.baseline.currentIndexChanged.connect(self.refresh)
        self.refresh()

    def refresh(self):
        from profiler.tier_report import report, summary

        try:
            self.text.setPlainText(summary(report(self.folder, self.baseline.currentData())))
        except (OSError, KeyError, ValueError, TypeError) as exc:
            self.text.setPlainText(str(exc))
