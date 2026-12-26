"""Select workloads and preserve per-model settings when editing a suite."""

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QGridLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QWidget,
)

from tt_explorer.ui.controls import select
from tt_trace.artifacts import load


class ModelPicker(QWidget):
    def __init__(self, catalog, output):
        super().__init__()
        self.catalog = catalog
        self.rows = {}
        self.overrides = {}
        grid = QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        for col, title in enumerate(("Models", "Input", "Passes", "Measured steps")):
            grid.addWidget(QLabel(title), 0, col)
        for i, name in enumerate(catalog.get("benchmarks", []), 1):
            spec = catalog["models"][name]
            check = QCheckBox(spec["title"])
            size, mode = QComboBox(), QComboBox()
            steps = QSpinBox()
            steps.setRange(1, 100000)
            steps.setValue(catalog["defaults"]["steps"])
            for n in spec["sizes"]:
                size.addItem(f"{n} features" if spec.get("vector") else f"{n} × {n}", n)
            for path in spec["backward_paths"]:
                mode.addItem("Inference" if path == "none" else f"Train · {path}", path)
            mode.setCurrentIndex(max(0, mode.findData("none")))
            self.rows[name] = (check, size, mode, steps)
            for col, field in enumerate(self.rows[name]):
                grid.addWidget(field, i, col)
                if col:
                    field.setAccessibleName(
                        f"{check.text()} · {grid.itemAtPosition(0, col).widget().text()}"
                    )
                    check.toggled.connect(
                        lambda on, widget=field, key=name, locked=col in (1, 2): widget.setEnabled(
                            on and not (locked and self.overrides.get(key, {}).get("reference"))
                        )
                    )
                    field.setEnabled(False)
            check.setChecked(i <= 2)
        bottom = len(self.rows) + 1
        for i, title in enumerate(("Select all", "Clear")):
            button = QPushButton(title)
            button.setAutoDefault(False)
            button.clicked.connect(lambda _, value=i == 0: self.choose(value))
            grid.addWidget(button, bottom, i)
        self.workers = QComboBox()
        self.workers.addItem("Auto · up to 2", "auto")
        for n in range(1, len(self.rows) + 1):
            self.workers.addItem(str(n), n)
        grid.addWidget(QLabel("Concurrent workers"), bottom + 1, 0)
        grid.addWidget(self.workers, bottom + 1, 1)
        self.continue_on_error = QCheckBox("Continue after failure")
        self.continue_on_error.setChecked(True)
        grid.addWidget(self.continue_on_error, bottom + 1, 2, 1, 2)
        self.baseline = QComboBox()
        self.baseline.setMinimumContentsLength(18)
        self.baseline.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.baseline.addItem("No baseline", None)
        for path in sorted(output.glob("suites/*/suite.json"), reverse=True):
            try:
                meta = load(path)
                if meta.get("status") != "running":
                    self.baseline.addItem(
                        f"{meta.get('name') or 'Suite'} · {path.parent.name}", path.parent.name
                    )
            except (ValueError, OSError, AttributeError):
                continue
        grid.addWidget(QLabel("Compare against"), bottom + 2, 0)
        grid.addWidget(self.baseline, bottom + 2, 1, 1, 3)
        self.initial = {}
        self.retry_of = None

    def choose(self, checked):
        for check, *_ in self.rows.values():
            check.setChecked(checked)

    def populate(self, suite, resolved):
        profiles = suite["profiles"]
        self.choose(False)
        self.retry_of = suite.get("retry_of")
        self.overrides = {}
        self.mixed = sorted(
            key
            for key in set().union(*profiles) - {"experiment", "size", "steps", "backward"}
            if any(p.get(key) != profiles[0].get(key) for p in profiles)
        )
        for p, spec in zip(profiles, resolved, strict=True):
            name = spec.experiment
            check, size, mode, steps = self.rows[name]
            check.setChecked(True)
            select(size, spec.size)
            select(mode, spec.backward)
            size.setEnabled(spec.reference is None)
            mode.setEnabled(spec.reference is None)
            count = spec.steps
            if type(count) is not int or not steps.minimum() <= count <= steps.maximum():
                raise ValueError(f"Invalid step count for {name}")
            steps.setValue(count)
            self.overrides[name] = p.copy()
        workers = suite.get("workers", "auto")
        if type(workers) is int and self.workers.findData(workers) < 0:
            self.workers.addItem(str(workers), workers)
        select(self.workers, workers)
        self.continue_on_error.setChecked(not suite.get("fail_fast", False))
        if (baseline := suite.get("baseline")) and self.baseline.findData(baseline) < 0:
            self.baseline.addItem(baseline, baseline)
        self.baseline.setCurrentIndex(max(0, self.baseline.findData(suite.get("baseline"))))
        base = dict(profiles[0])
        for k in ("timeout", "profiler_program_support_count", "reference", "name", "description"):
            base.pop(k, None)
        for key in ("name", "description"):
            if suite.get(key):
                base[key] = suite[key]
        return base

    def configuration(self, base):
        profiles = []
        changed = {
            k for k in self.initial.keys() | base.keys() if self.initial.get(k) != base.get(k)
        }
        order = dict.fromkeys((*self.overrides, *self.rows))
        for name in order:
            check, size, mode, steps = self.rows[name]
            if check.isChecked():
                p = self.overrides.get(name, base).copy()
                for key in changed:
                    if key in base:
                        p[key] = base[key]
                    else:
                        p.pop(key, None)
                if p.get("backend") != "ttsim":
                    for key in ("noc", "tt_mode", *self.catalog["optimizations"]):
                        p.pop(key, None)
                if not p.get("noc"):
                    p.pop("profiler_program_support_count", None)
                if "reference" in p:
                    p.pop("seed", None)
                else:
                    p["size"] = size.currentData()
                p.update(experiment=name, backward=mode.currentData(), steps=steps.value())
                profiles.append(p)
        if not profiles:
            raise ValueError("Choose at least one model")
        if len(profiles) == 1 and not self.overrides:
            return profiles[0]
        result = {
            "version": 1,
            "profiles": profiles,
            "workers": self.workers.currentData(),
            "fail_fast": not self.continue_on_error.isChecked(),
        }
        for k in ("name", "description"):
            if base.get(k):
                result[k] = base[k]
        if self.retry_of:
            result["retry_of"] = self.retry_of
        if self.baseline.currentData():
            result["baseline"] = self.baseline.currentData()
        return result
