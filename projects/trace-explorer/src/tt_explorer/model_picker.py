"""Select suite workloads using only the profiler's JSON catalogue."""

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QGridLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QWidget,
)

from tt_trace.artifacts import load

TITLES = {
    "tiny_cnn": "Tiny CNN",
    "tiny_mlp": "Tiny MLP",
    "resnet18": "ResNet-18",
    "alexnet": "AlexNet",
    "residual_cnn": "Residual CNN",
    "encoder_decoder_cnn": "Encoder-decoder CNN",
}


class ModelPicker(QWidget):
    def __init__(self, catalog, output):
        super().__init__()
        self.catalog = catalog
        self.rows = {}
        grid = QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        for col, title in enumerate(("Models", "Input", "Passes", "Measured steps")):
            grid.addWidget(QLabel(title), 0, col)
        for i, name in enumerate(catalog.get("benchmarks", []), 1):
            spec = catalog["models"][name]
            check = QCheckBox(TITLES.get(name, name))
            size, mode = QComboBox(), QComboBox()
            steps = QSpinBox()
            steps.setRange(1, 100000)
            steps.setValue(catalog["defaults"]["steps"])
            for n in spec["sizes"]:
                size.addItem(f"{n} features" if spec.get("vector") else f"{n} × {n}", n)
            for path in spec["backward_paths"]:
                mode.addItem("Inference" if path == "none" else f"Train · {path}", path)
            mode.setCurrentIndex(mode.findData("none"))
            self.rows[name] = (check, size, mode, steps)
            for col, field in enumerate(self.rows[name]):
                grid.addWidget(field, i, col)
                if col:
                    field.setAccessibleName(
                        f"{check.text()} · {grid.itemAtPosition(0, col).widget().text()}"
                    )
                    check.toggled.connect(field.setEnabled)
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
        self.overrides = {}
        self.retry_of = None

    def choose(self, checked):
        for check, *_ in self.rows.values():
            check.setChecked(checked)

    def populate(self, suite):
        from .profile_dialog import select

        profiles = suite["profiles"]
        if not isinstance(profiles, list) or not profiles or not self.rows:
            raise ValueError("Choose a supported suite with at least one model")
        self.choose(False)
        self.retry_of = suite.get("retry_of")
        self.overrides = {}
        for p in profiles:
            if not isinstance(p, dict) or p.get("version") != 1:
                raise ValueError("Invalid profile in suite")
            name = p["experiment"]
            if name not in self.rows or name in self.overrides or "reference" in p:
                raise ValueError("Suite editor needs distinct models with generated fixtures")
            check, size, mode, steps = self.rows[name]
            check.setChecked(True)
            spec = self.catalog["models"][name]
            select(size, p.get("size", spec["sizes"][0]))
            select(mode, p.get("backward", spec["backward_paths"][0]))
            count = p.get("steps", self.catalog["defaults"]["steps"])
            if type(count) is not int or not steps.minimum() <= count <= steps.maximum():
                raise ValueError(f"Invalid step count for {name}")
            steps.setValue(count)
            self.overrides[name] = {
                k: p[k] for k in ("timeout", "profiler_program_support_count") if k in p
            }
            shared = set(p) | set(profiles[0])
            for k in shared - {
                "experiment",
                "size",
                "backward",
                "steps",
                "timeout",
                "profiler_program_support_count",
                "name",
                "description",
            }:
                if profiles[0].get(k) != p.get(k):
                    raise ValueError(f"Suite editor requires a shared {k} setting")
        workers = suite.get("workers", "auto")
        if type(workers) is int and workers > len(self.rows):
            workers = len(self.rows)
        select(self.workers, workers)
        self.continue_on_error.setChecked(not suite.get("fail_fast", False))
        self.baseline.setCurrentIndex(max(0, self.baseline.findData(suite.get("baseline"))))
        base = dict(profiles[0])
        for k in ("timeout", "profiler_program_support_count"):
            base.pop(k, None)
        for key in ("name", "description"):
            if suite.get(key):
                base[key] = suite[key]
        return base

    def configuration(self, base):
        profiles = []
        for name, (check, size, mode, steps) in self.rows.items():
            if check.isChecked():
                overrides = self.overrides.get(name, {}).copy()
                if not base.get("noc"):
                    overrides.pop("profiler_program_support_count", None)
                profiles.append(
                    {
                        **overrides,
                        **base,
                        "experiment": name,
                        "size": size.currentData(),
                        "backward": mode.currentData(),
                        "steps": steps.value(),
                    }
                )
        if not profiles:
            raise ValueError("Choose at least one model")
        if len(profiles) == 1 and not self.retry_of:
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
