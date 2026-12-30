"""Edit capture settings using the optional profiler's lightweight catalogue."""

from contextlib import ExitStack
from pathlib import Path

from PySide6.QtCore import QSignalBlocker
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from tt_explorer.analysis.data import run_choices
from tt_explorer.profiling.help import (
    FIDELITIES,
    PRECISIONS,
    XLA_MODE_HELP,
    XLA_MODE_HINTS,
    XLA_MODE_LABEL,
    guidance,
    set_guidance,
)
from tt_explorer.profiling.model_picker import ModelPicker
from tt_explorer.profiling.patches import PatchPicker, fix_summary
from tt_explorer.ui.controls import combo, select
from tt_explorer.ui.style import AMBER
from tt_trace.artifacts import load, save, saved_profile, saved_suite, step_counts
from tt_trace.benchmarks import XLA_MODES
from tt_trace.history import PURPOSES, diagnostic, purpose_id, suggested_purpose

SINGLE_MODEL_FIELDS = ("experiment", "variant", "reference", "size", "steps", "backward")


class CompilerField(QWidget):
    """Group the compiler setting, experimental badge and reset action."""

    def __init__(self, box, option, default):
        super().__init__()
        self.box, self.option, self.default = box, option, default
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(box, 1)
        if option.get("experimental"):
            badge = QLabel("Experimental")
            badge.setStyleSheet(f"color:{AMBER}; font-size:11px; font-weight:600")
            row.addWidget(badge)
        self.reset = QPushButton("Reset")
        self.reset.setAutoDefault(False)
        self.reset.setAccessibleName(f"Reset {option['label']}")
        self.reset.setToolTip(f"Modified · Reset to {box.itemText(box.findData(default))}")
        self.reset.clicked.connect(self.restore)
        row.addWidget(self.reset)

    def restore(self):
        select(self.box, self.default)

    @property
    def modified(self):
        return self.box.currentIndex() < 0 or self.box.currentData() != self.default

    def refresh(self, label, reason, inference):
        option = self.option
        self.reset.setVisible(self.modified and not reason)
        self.box.setEnabled(not reason)

        status = " · Experimental" if option.get("experimental") else ""
        if self.modified and not reason:
            status += " · Modified"
        advice = option.get("recommendation")
        if inference:
            advice = option.get("inference_recommendation") or advice
        set_guidance(
            self.box,
            label,
            option["help"],
            f"Requires suite patch: {option['requires_patch']}."
            if option.get("requires_patch")
            else "",
            option.get("tradeoff"),
            option.get("measure"),
            advice if not reason else "",
            reason=reason,
            status=status,
        )


class ProfileDialog(QDialog):
    def __init__(self, parent, catalog, output, profile=None):
        super().__init__(parent)
        self.setWindowTitle("Duplicate profile" if profile else "New profile")
        screen = self.screen().availableGeometry()
        self.resize(min(900, screen.width() - 20), min(830, screen.height() - 60))
        self.catalog, self.output = catalog, output
        self.fields = {}
        self.request = None
        self.labels = {}
        self.tt_noc = True
        self.references = {
            str(p): m
            for p, m in run_choices(output)
            if m.get("backend") == "cpu" and m.get("status") == "completed"
        }
        root = QVBoxLayout(self)
        self.tabs = QTabWidget()
        root.addWidget(self.tabs)
        self.page("Workload")
        self.workload = self.form
        self.text("name", "Profile name", "Optional")
        self.text("description", "Description", "What changed?")
        self.purpose = QComboBox()
        self.purpose.setAccessibleName("History category")
        self.manual_purpose = None
        self.retry_purpose = None
        for key, label in PURPOSES.items():
            self.purpose.addItem(label, key)
        self.purpose.setToolTip(
            "Use Performance for timed milestones, Verification for correctness checks, "
            "Experiments for trials, and Diagnostics for probes."
        )
        category = QHBoxLayout()
        category.addWidget(self.purpose, 1)
        self.reset_purpose = QPushButton("Use suggestion")
        self.reset_purpose.setAutoDefault(False)
        self.reset_purpose.clicked.connect(self.restore_purpose)
        category.addWidget(self.reset_purpose)
        self.form.addRow("History category", category)
        self.choice("backend", "Backend")
        self.choice("frontend", "Frontend")
        self.choice("stack", "Compiler stack")
        self.choice("execution", "Execution")
        self.multi = QCheckBox("Select multiple models")
        self.multi.setEnabled(bool(catalog["benchmarks"]))
        selection = QHBoxLayout()
        selection.addWidget(self.multi)
        selection.addStretch()
        self.patch_button = QPushButton()
        self.patch_button.setAutoDefault(False)
        selection.addWidget(self.patch_button)
        self.form.addRow(selection)
        self.picker = ModelPicker(catalog, output, self.form_values)
        self.form.addRow(self.picker)
        self.choice("experiment", "Model")
        self.text("variant", "Variant", "Optional label for this configuration")
        model_box = self.fields["experiment"]
        for name, spec in catalog["models"].items():
            row = model_box.findData(name)
            model_box.setItemText(row, spec["title"])
            model_box.view().setRowHidden(
                row,
                name not in catalog["benchmarks"]
                and not spec.get("submodule")
                and not spec.get("standalone_diagnostic"),
            )
        self.choice("reference", "CPU reference", [])
        self.choice("size", "Image size", [])
        self.text("seed", "Seed")
        self.text("steps", "Measured steps")
        self.text("warmup", "Warm-up steps", "0")
        self.choice("backward", "Backward path")
        self.choice("precision", "Input precision")
        self.choice("noc", "Capture mode", [False, "benchmark", True])
        for index, title in enumerate(
            ("Minimal · operations", "Benchmark · device cycles", "Full · cycles and NoC traffic")
        ):
            self.fields["noc"].setItemText(index, title)
        self.warning = QLabel()
        self.warning.setWordWrap(True)
        self.warning.setObjectName("sub")
        self.form.addRow(self.warning)
        self.page("Compiler")
        self.compiler = {}
        self.compiler_notice = QLabel(
            "Select TT-Sim on the Workload tab to edit compiler settings."
        )
        self.compiler_notice.setWordWrap(True)
        self.form.addRow(self.compiler_notice)
        self.maximum_performance = QPushButton("Maximum performance")
        self.maximum_performance.setAutoDefault(False)
        self.maximum_performance.setToolTip(
            "Try level 2 with HiFi4, FP32 accumulation, constant evaluation, "
            "Conv + BatchNorm and D2M fusion. Check accuracy and timings before choosing a baseline."
        )
        self.maximum_performance.clicked.connect(self.apply_maximum_performance)
        self.form.addRow(self.maximum_performance)
        self.sweep = QPushButton("Design sweep…")
        self.sweep.setAutoDefault(False)
        self.sweep.clicked.connect(self.design_sweep)
        self.form.addRow(self.sweep)
        self.reset_compiler = QPushButton("Reset compiler settings")
        self.reset_compiler.setAutoDefault(False)
        self.reset_compiler.clicked.connect(self.restore_compiler)
        self.heading("TT-XLA", self.reset_compiler)
        self.choice(
            "tt_mode", XLA_MODE_LABEL, compiler={"label": XLA_MODE_LABEL, "help": XLA_MODE_HELP}
        )
        self.xla_hint = QLabel()
        self.xla_hint.setWordWrap(True)
        self.form.addRow("", self.xla_hint)
        stage = ""
        for key, option in catalog["optimizations"].items():
            if stage != option["stage"]:
                stage = option["stage"]
                self.heading(stage)
            self.choice(key, option["label"], [None, *option["choices"]], compiler=option)
        self.page("Checks && runtime")
        self.heading("Numerical limits")
        for key, label in [
            ("atol", "Absolute"),
            ("rtol", "Relative"),
            ("relative_l2", "Relative L2"),
        ]:
            self.text(key, label)
        self.heading("Execution")
        self.text("probe_relu", "ReLU probes", "Off · module pattern, e.g. layer4.*")
        self.text("probe_batchnorm", "BatchNorm probes", "Off · module pattern, e.g. layer4.*")
        self.text("timeout", "Timeout (seconds)", "Unlimited")
        self.text("profiler_program_support_count", "Profiler buffer (programs)", "Automatic")
        self.directory = QLabel(str(output.resolve()))
        self.directory.setWordWrap(True)
        self.add_row("output", "Output", self.directory)
        self.patches = PatchPicker(
            output,
            catalog.get("performance_patches", ()),
            catalog.get("candidate_patches", ()),
            fix_sets=catalog.get("fix_sets", {}),
            precision=catalog.get("precision_patches", ()),
        )
        self.patch_tab = self.tabs.addTab(self.patches, "Optional patches")
        self.patch_button.clicked.connect(lambda: self.tabs.setCurrentIndex(self.patch_tab))
        self.patches.changed.connect(self.patch_summary)
        source = QHBoxLayout()
        self.source_kind = QComboBox()
        self.source_kind.addItem("Git revision", "revision")
        self.source_kind.addItem("Saved snapshot", "snapshot")
        self.revision = QLineEdit()
        self.allow_dirty = QCheckBox("Freeze local edits")
        self.allow_dirty.setToolTip(
            "Include non-ignored untracked files in an experimental snapshot."
        )
        self.experimental = QCheckBox("Experiments store")
        for widget in (self.source_kind, self.revision, self.allow_dirty, self.experimental):
            source.addWidget(widget)
        root.addLayout(source)
        self.message = QLabel()
        self.message.setWordWrap(True)
        root.addWidget(self.message)
        actions = QHBoxLayout()
        root.addLayout(actions)
        for label, slot in [
            ("Load preset", self.read),
            ("Save preset", self.write),
            ("Cancel", self.reject),
            ("Run profile", self.submit),
        ]:
            if label == "Cancel":
                actions.addStretch()
            button = QPushButton(label)
            button.setAutoDefault(False)
            button.clicked.connect(slot)
            actions.addWidget(button)
        button.setDefault(True)
        self.submit_button = button
        self.multi.toggled.connect(self.mode_changed)
        self.fields["experiment"].currentIndexChanged.connect(self.model_changed)
        self.fields["backend"].currentIndexChanged.connect(self.backend_changed)
        self.fields["backend"].currentIndexChanged.connect(self.show_destination)
        self.allow_dirty.toggled.connect(self.show_destination)
        self.source_kind.currentIndexChanged.connect(self.show_destination)
        self.revision.textChanged.connect(self.show_destination)
        self.experimental.toggled.connect(self.show_destination)
        self.purpose.currentIndexChanged.connect(self.purpose_changed)
        for key in ("probe_relu", "probe_batchnorm"):
            self.fields[key].textChanged.connect(self.show_destination)
        self.patches.changed.connect(self.show_destination)
        self.fields["frontend"].currentIndexChanged.connect(self.frontend_changed)
        self.fields["stack"].currentIndexChanged.connect(self.update_options)
        self.fields["execution"].currentIndexChanged.connect(self.update_options)
        self.fields["reference"].currentIndexChanged.connect(self.reference_changed)
        for key in self.picker.option_keys:
            shared = self.fields[key]
            shared.setPlaceholderText("Mixed · choose to set all")
            shared.currentIndexChanged.connect(lambda _, k=key: self.shared_changed(k))
        self.picker.options_changed.connect(self.sync_options)
        for key in ("experiment", "reference", "noc", "precision", "backward", *self.compiler):
            self.fields[key].currentIndexChanged.connect(self.update_options)
        if profile is None:
            self.populate({"version": 1, "backend": "ttsim", "noc": True})
            self.multi.setChecked(bool(self.picker.rows))
        else:
            self.populate(profile)
        self.show_destination()

    def purpose_changed(self):
        self.manual_purpose = self.purpose.currentData()
        self.show_destination()

    def restore_purpose(self):
        self.manual_purpose = None
        self.show_destination()

    def show_destination(self):
        from profiler import workspace

        dirty = self.allow_dirty.isChecked()
        saved = self.source_kind.currentData() == "snapshot"
        self.revision.setPlaceholderText(
            "Trusted snapshot ID" if saved else "Clean HEAD or trusted Git ref"
        )
        self.revision.setDisabled(dirty)
        self.source_kind.setDisabled(dirty)
        self.selection = {"experimental": self.experimental.isChecked()}
        text = self.revision.text().strip()
        if not dirty and text:
            self.selection[self.source_kind.currentData()] = text
        patches = (
            self.patches.configuration()
            if self.multi.isChecked() and self.value("backend") == "ttsim"
            else {}
        )
        forced = dirty or workspace.candidate_selection(patches)
        if saved and not dirty and text:
            try:
                manifest, _ = workspace.Store(workspace.SHARED_OUTPUT).metadata(text)
                forced |= manifest["source"]["dirty"]
            except (ValueError, OSError, KeyError):
                self.directory.setText("Enter an available snapshot ID.")
                return
        try:
            request = self.configuration()
        except (ValueError, KeyError, TypeError):
            # The user may still be editing a number or selecting suite models.
            request = {"backend": self.value("backend"), "device_timing": bool(self.value("noc"))}
        suggestion = suggested_purpose(
            request.get("profiles", [request]),
            experimental=forced
            or self.experimental.isChecked()
            or self.output.name == "experiments",
            patched=bool(patches.get("performance_patches")),
        )
        inherited = self.retry_purpose if request.get("retry_of") else None
        purpose = inherited or self.manual_purpose or suggestion
        with QSignalBlocker(self.purpose):
            select(self.purpose, purpose)
        self.purpose.setEnabled(not inherited)
        self.reset_purpose.setVisible(bool(self.manual_purpose and not inherited))
        self.reset_purpose.setToolTip(f"Suggested: {PURPOSES[suggestion]}")
        self.selection["purpose"] = purpose
        forced |= purpose == "candidate"
        self.experimental.setDisabled(forced)
        self.selection["experimental"] |= forced
        try:
            output = workspace.store_for(self.output, self.selection["experimental"])
            if dirty or text:
                self.directory.setText(f"{'Working files' if dirty else text} → {output}")
            else:
                managed = self.value("backend") == "ttsim" or self.selection["experimental"]
                self.directory.setText(workspace.destination(output, managed=managed))
        except (OSError, ValueError) as exc:
            self.directory.setText(str(exc))

    def mode_changed(self):
        multi = self.multi.isChecked()
        self.workload.setRowVisible(self.picker, multi)
        for k in SINGLE_MODEL_FIELDS:
            self.workload.setRowVisible(self.fields[k], not multi)
        if multi:
            select(self.fields["reference"], None)
        self.sync_options()

    def patch_summary(self):
        names = self.patches.configuration().get("performance_patches", [])
        self.patch_button.setText(f"Optional patches: {len(names)}…")
        self.patch_button.setToolTip(
            self.patches.status.text() if names else "Use the standard build"
        )

    def shared_changed(self, key):
        if self.multi.isChecked():
            self.picker.set_shared(key, self.value(key))

    def sync_options(self):
        """Reflect row choices without applying the shared control back to every row."""
        backend = self.value("backend")
        for key in self.picker.option_keys:
            shared = self.fields[key]
            with QSignalBlocker(shared):
                if self.multi.isChecked():
                    choices = self.picker.selected_values(key, backend)
                    if len(choices) > 1:
                        shared.setCurrentIndex(-1)
                    elif choices:
                        select(shared, choices.pop())
                elif shared.currentIndex() < 0:
                    default = self.catalog["defaults"].get(key)
                    if key == "precision":
                        default = self.catalog["precision"][backend]
                    select(shared, default)
        self.update_options()

    def page(self, name):
        area = QScrollArea()
        area.setWidgetResizable(True)
        body = QWidget()
        self.form = QFormLayout(body)
        self.form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.form.setVerticalSpacing(10)
        area.setWidget(body)
        self.tabs.addTab(area, name)

    def heading(self, name, action=None):
        heading = QLabel(name)
        heading.setObjectName("heading")
        if action is None:
            self.form.addRow(heading)
        else:
            row = QHBoxLayout()
            row.addWidget(heading)
            row.addStretch()
            row.addWidget(action)
            self.form.addRow(row)

    def add_row(self, key, label, widget):
        self.form.addRow(label, widget)
        self.labels[key] = self.form.labelForField(widget)

    def text(self, key, label, placeholder=""):
        edit = QLineEdit()
        edit.setAccessibleName(label)
        edit.setPlaceholderText(placeholder)
        self.fields[key] = edit
        self.add_row(key, label, edit)

    def choice(self, key, label, items=None, compiler=None):
        box = combo(label)
        box.setToolTip("")
        box.setMinimumContentsLength(15)
        names = {
            "cpu": "CPU",
            "ttsim": "TT-Sim · Blackhole",
            "reference": "Reference · TT-Sim 1.10.3",
            "aligned": "Aligned · TT-Sim 1.10.8",
            **{k: v["label"] for k, v in self.catalog["frontends"].items()},
            "none": "Inference only",
            **PRECISIONS,
            None: "Compiler default",
        }
        if key == "math_fidelity":
            names.update(FIDELITIES)
        if key == "tt_mode":
            names.update(XLA_MODES)
        if key == "optimization_level":
            names.update(
                {
                    0: "0 · Baseline",
                    1: "1 · Optimizer and fusion",
                    2: "2 · Also optimize memory layouts",
                }
            )
        for value in self.catalog["choices"][key] if items is None else items:
            title = (
                ("On" if value else "Off") if type(value) is bool else names.get(value, str(value))
            )
            box.addItem(title, value)
        self.fields[key] = box
        if compiler:
            field = CompilerField(box, compiler, self.catalog["defaults"].get(key))
            self.compiler[key] = field
            self.add_row(key, label, field)
            self.labels[key].setBuddy(box)
        else:
            self.add_row(key, label, box)

    def restore_compiler(self):
        for key, field in self.compiler.items():
            field.restore()
            self.shared_changed(key)

    def design_sweep(self):
        from .sweep import SweepDialog

        if data := self.validated():
            editor = SweepDialog(self, data)
            if editor.exec():
                self.populate(editor.result_data["suite"])
            editor.deleteLater()

    def apply_maximum_performance(self):
        for key, value in self.catalog["maximum_performance"].items():
            select(self.fields[key], value)
            self.shared_changed(key)

    def value(self, key):
        return self.fields[key].currentData()

    def model_changed(self, *, reference=None):
        model = self.catalog["models"][self.value("experiment")]
        if self.value("experiment") == "batchnorm_check":
            self.fields["steps"].setText("1")
            self.fields["warmup"].setText("0")
        sizes = self.fields["size"]
        sizes.clear()
        self.labels["size"].setText("Input features" if model["vector"] else "Image size")
        for size in model["sizes"]:
            sizes.addItem(str(size) if model["vector"] else f"{size} × {size}", size)
        refs = self.fields["reference"]
        with QSignalBlocker(refs):
            refs.clear()
            refs.addItem("Generate eager CPU reference", None)
            for path, meta in self.references.items():
                if meta["experiment"] == self.value("experiment"):
                    refs.addItem(Path(path).name, path)
            select(refs, reference)
        self.reference_changed()

    def reference_changed(self):
        meta = self.references.get(self.value("reference"))
        for key in ("size", "seed"):
            self.fields[key].setEnabled(meta is None)
        set_guidance(
            self.fields["size"],
            self.labels["size"],
            reason="The selected CPU reference supplies the image size." if meta else "",
        )
        if meta:
            select(self.fields["size"], meta["size"])
            self.fields["seed"].setText(str(meta["seed"]))
            self.fields["steps"].setText(str(step_counts(meta)[1]))
        model = self.catalog["models"][self.value("experiment")]
        paths = model["backward_paths"]
        default = paths[0]
        if meta:
            default = "none" if meta.get("backward") == "none" else "native"
        backward = self.fields["backward"]
        for i in range(backward.count()):
            path = backward.itemData(i)
            allowed = path in paths and (not meta or (path == "none") == (default == "none"))
            backward.model().item(i).setEnabled(allowed)
        select(backward, default)

    def backend_changed(self):
        with QSignalBlocker(self.fields["frontend"]):
            select(
                self.fields["frontend"], "xla" if self.value("backend") == "ttsim" else "pytorch"
            )
        select(self.fields["execution"], "compiled")
        select(self.fields["stack"], "reference")
        select(self.fields["noc"], self.value("backend") == "ttsim" and self.tt_noc)
        select(self.fields["precision"], self.catalog["precision"][self.value("backend")])
        self.shared_changed("precision")
        self.sync_options()

    def frontend_changed(self):
        crank = self.value("frontend") == "crank"
        # An explicit level on one frontend must not opt the other into it.
        select(self.fields["optimization_level"], None)
        select(self.fields["stack"], "aligned" if crank else "reference")
        select(
            self.fields["execution"],
            self.catalog["frontends"][self.value("frontend")]["execution"][0],
        )
        if crank:
            select(self.fields["noc"], False)
            select(self.fields["precision"], "bfloat16")
            self.shared_changed("precision")
            if self.value("backward") == "matmul":
                select(self.fields["backward"], "native")
        self.update_options()

    def update_options(self):
        tt = self.value("backend") == "ttsim"
        frontend = self.value("frontend")
        crank = frontend == "crank"
        crank_compiled = crank and self.value("execution") != "eager"
        xla = tt and not crank
        aligned = self.value("stack") == "aligned"
        self.patches.set_stack(aligned, xla=xla, crank=crank)
        if xla:
            self.tt_noc = self.value("noc")
        model_box = self.fields["experiment"]
        dynamic = model_box.findData("dynamic_mlp")
        if dynamic >= 0:
            model_box.view().setRowHidden(dynamic, xla)
        batchnorm = model_box.findData("batchnorm_check")
        if batchnorm >= 0:
            model_box.view().setRowHidden(batchnorm, crank)
        for key, choices in (
            (
                "frontend",
                [
                    k
                    for k, f in self.catalog["frontends"].items()
                    if f["target"] == self.value("backend")
                ],
            ),
            ("execution", self.catalog["frontends"][frontend]["execution"]),
            ("precision", self.catalog["frontends"][frontend]["precision"]),
        ):
            box = self.fields[key]
            for i in range(box.count()):
                box.model().item(i).setEnabled(box.itemData(i) in choices)
        warning = ""
        if tt and self.value("backward") == "native":
            warning = self.catalog["models"][self.value("experiment")]["training_warning"]
        if self.multi.isChecked():
            warning = (
                "Training on TT-Sim is experimental. Available paths depend on the model."
                if tt
                else ""
            )
        if crank:
            fixes = self.catalog.get("fix_sets", {}).get("crank", {})
            level = self.value("optimization_level") if crank_compiled else 0
            level_text = (
                "mixed levels"
                if crank_compiled and self.fields["optimization_level"].currentIndex() < 0
                else f"level {level or 0}"
            )
            warning = (
                f"Experimental TT-Crank · {len(fixes)} shared backend fixes · BF16 · {level_text} · "
                "one worker. CPU fallbacks stop the run. Host timing includes output readback."
            )
        elif xla and aligned:
            warning = (
                "Experimental TT-XLA · aligned compiler. Uses the aligned standard fixes. "
                + warning
            )
        self.warning.setText(warning)
        self.warning.setToolTip(fix_summary(fixes) if crank else "")
        self.warning.setVisible(bool(warning))
        notice = "Select TT-Sim on the Workload tab to edit compiler settings."
        if crank:
            notice = (
                "TT-Crank defaults to level 0. Levels 1 and 2 use HiFi4 and FP32 accumulation."
                if crank_compiled
                else "TT-Crank eager uses level 0. Choose regional or compiled to change it."
            )
        self.compiler_notice.setText(notice)
        self.compiler_notice.setVisible(not xla)
        self.xla_hint.setVisible(xla)
        self.xla_hint.setText(
            XLA_MODE_HINTS.get(
                self.value("tt_mode"), "Mixed execution modes. Compare timings within each mode."
            )
        )
        self.maximum_performance.setEnabled(xla and bool(self.catalog.get("maximum_performance")))
        self.sweep.setEnabled(xla)
        self.picker.show_fidelity(xla and "math_fidelity" in self.compiler)
        suite_tt = tt and self.multi.isChecked()
        self.patch_button.setVisible(suite_tt)
        self.tabs.setTabVisible(self.patch_tab, suite_tt)
        self.update_profile_fields()
        for key, field in self.compiler.items():
            reason = ""
            if crank_compiled and key != "optimization_level":
                reason = "This setting requires TT-XLA."
            elif not xla and not crank_compiled:
                reason = self.compiler_notice.text()
            elif key == "const_eval_cpu" and self.value("const_eval") is False:
                reason = "Constant evaluation is Off. Select On or Compiler default first."
            field.refresh(self.labels[key], reason, self.value("backward") == "none")
        self.reset_compiler.setEnabled(xla and any(f.modified for f in self.compiler.values()))
        precision = self.value("precision")
        for key in ("atol", "rtol", "relative_l2"):
            default = self.catalog["tolerances"][precision][key] if precision else "per run"
            self.fields[key].setPlaceholderText(f"Default: {default}")
        self.show_destination()

    def update_profile_fields(self):
        model, backend = self.value("experiment"), self.value("backend")
        reference = self.references.get(self.value("reference"))
        disabled = {}
        if self.value("frontend") != "crank" or self.value("execution") != "compiled":
            disabled["probe_batchnorm"] = "BatchNorm probes require compiled TT-Crank training."
        if self.value("execution") != "compiled" or (
            self.value("frontend") == "xla" and self.value("tt_mode") == "default"
        ):
            disabled["probe_relu"] = (
                "ReLU probes require compiled training (TT-XLA needs Diagnostics)."
            )
        if backend == "cpu":
            disabled["frontend"] = "CPU captures use PyTorch."
            disabled["stack"] = "CPU runs have no Tenstorrent compiler stack."
        elif self.value("frontend") == "crank":
            disabled["stack"] = "TT-Crank uses the aligned compiler revisions."
        if self.value("frontend") == "xla":
            disabled["execution"] = (
                "Choose the TT-XLA execution mode on the Compiler tab. Select TT-Crank or CPU for regional execution."
            )
        if self.catalog["models"][model]["forward_only"]:
            disabled["backward"] = "This model supports inference only."
        elif reference and reference.get("backward") == "none":
            disabled["backward"] = "The selected CPU reference is for inference only."
        if backend != "ttsim":
            disabled["noc"] = "Select TT-Sim on the Workload tab."
        if backend != "ttsim" or not self.value("noc"):
            disabled["profiler_program_support_count"] = (
                "Select TT-Sim and Benchmark or Full capture on the Workload tab."
            )
        tips = guidance(
            self.catalog, model, backend, self.value("precision"), self.value("backward"), reference
        )
        for key, description in tips.items():
            reason = disabled.get(key, "")
            field = self.directory if key == "output" else self.fields[key]
            field.setEnabled(not reason)
            if key == "backward" and reason:
                description = ""
            set_guidance(field, self.labels[key], description, reason=reason)

    def populate(self, profile):
        from profiler.api import resolve_job

        if isinstance(profile, dict) and "run_id" in profile:
            profile = saved_profile(profile)
        job = resolve_job(profile, self.output)
        self.manual_purpose = self.retry_purpose = None
        if original := (job.suite or {}).get("retry_of"):
            marker = saved_suite(self.output, original) / "suite.json"
            if marker.is_file():
                purpose = purpose_id(load(marker).get("provenance", {}).get("purpose"))
                if purpose in PURPOSES:
                    self.retry_purpose = purpose
        spec = job.profiles[0]
        multi = job.suite is not None
        reference = None
        with QSignalBlocker(self.picker):
            if multi:
                profile = self.picker.populate(profile, job.profiles)
            else:
                if spec.reference:
                    reference = str(spec.reference)
                    if reference not in self.references:
                        self.references[reference] = load(spec.reference / "manifest.json")
                self.picker.clear_overrides(
                    {**profile, "precision": spec.precision, "tt_mode": spec.tt_mode}
                )

        self.patches.populate(job.suite or {}, job.profiles)
        # Populate related controls together, without reacting to intermediate choices.
        values = {**self.catalog["defaults"], **profile}
        with ExitStack() as blockers:
            for widget in (self.multi, *self.fields.values()):
                blockers.enter_context(QSignalBlocker(widget))
            self.multi.setChecked(multi)
            for key, field in self.fields.items():
                if isinstance(field, QLineEdit):
                    field.setText("" if values.get(key) is None else str(values[key]))
            self.fields["timeout"].setPlaceholderText(
                "Mixed · per model" if multi and "timeout" in self.picker.mixed else "Unlimited"
            )
            select(self.fields["backend"], spec.backend)
            select(self.fields["frontend"], spec.frontend)
            select(self.fields["stack"], spec.stack or "reference")
            select(self.fields["execution"], spec.execution)
            select(self.fields["experiment"], spec.experiment)
            self.model_changed(reference=reference)
            self.fields["steps"].setText(str(spec.steps))
            select(self.fields["size"], spec.size)
            select(self.fields["backward"], spec.backward)
            select(self.fields["precision"], spec.precision)
            select(
                self.fields["noc"], "benchmark" if spec.device_timing and not spec.noc else spec.noc
            )
            select(self.fields["tt_mode"], spec.tt_mode or self.catalog["defaults"]["tt_mode"])
            for key in self.catalog["optimizations"]:
                select(self.fields[key], spec.optimizations.get(key))
        self.allow_dirty.setChecked(False)
        self.message.clear()
        self.mode_changed()
        if multi:
            self.picker.initial = self.form_values()
            if self.picker.mixed:
                self.message.setText(
                    "Per-model values retained until edited: " + ", ".join(self.picker.mixed)
                )

    def form_values(self):
        result = {"version": 1}
        for key, field in self.fields.items():
            if self.multi.isChecked() and key in SINGLE_MODEL_FIELDS:
                continue
            if not field.isEnabled() and key != "backward":
                continue
            if isinstance(field, QComboBox):
                value = field.currentData()
                if key == "noc":
                    result.update(noc=value is True, device_timing=value is not False)
                elif value is not None:
                    result[key] = value
                continue
            text = field.text().strip()
            if not text and key not in ("steps", "seed"):
                continue
            if key in ("name", "description", "variant", "probe_relu", "probe_batchnorm"):
                result[key] = text
            elif key in ("atol", "rtol", "relative_l2"):
                result[key] = float(text)
            else:
                result[key] = int(text)
        if result.get("frontend") == "crank":
            result["stack"] = "aligned"
        return result

    def configuration(self):
        result = self.form_values()
        if (
            self.patches.locked
            and self.patches.original
            and (not self.multi.isChecked() or result["backend"] != "ttsim")
        ):
            raise ValueError("Retry this patched suite with TT-Sim and Select multiple models.")
        if not self.multi.isChecked():
            return result
        patches = self.patches.configuration() if result["backend"] == "ttsim" else {}
        return self.picker.configuration(result, patches)

    def validated(self):
        from profiler.api import resolve_job

        try:
            settings = self.configuration()
            job = resolve_job(settings, self.output)
            if self.purpose.currentData() == "benchmark" and (
                self.selection.get("experimental")
                or self.output.name == "experiments"
                or any(
                    p.backend != "ttsim" or not p.device_timing or diagnostic(vars(p))
                    for p in job.profiles
                )
            ):
                raise ValueError(
                    "Performance requires a timed TT-Sim run in the official store without diagnostic probes."
                )
            return settings
        except (ValueError, KeyError, OSError, TypeError) as exc:
            self.message.setText(str(exc))
            return None

    def read(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load profile", "", "Profiles (*.json)")
        if path:
            try:
                self.populate(load(Path(path)))
            except (OSError, KeyError, TypeError, ValueError) as exc:
                self.message.setText(str(exc))

    def write(self):
        if values := self.validated():
            path, _ = QFileDialog.getSaveFileName(
                self, "Save profile", "profile.json", "Profiles (*.json)"
            )
            if path:
                try:
                    save(Path(path), values)
                    self.message.setText("Preset saved")
                except OSError as exc:
                    self.message.setText(str(exc))

    def submit(self):
        if (
            not self.allow_dirty.isChecked()
            and self.source_kind.currentData() == "snapshot"
            and not self.revision.text().strip()
        ):
            self.message.setText("Enter a trusted snapshot ID.")
            return
        self.request = self.validated()
        if self.request is not None:
            self.accept()
