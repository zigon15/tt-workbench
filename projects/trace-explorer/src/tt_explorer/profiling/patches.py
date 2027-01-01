"""Select optional compiler patches in application order."""

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from tt_trace.patches import CRANK_REPOS, patch_id, patch_label


def fix_summary(groups):
    lines = []
    for name, ids in groups.items():
        repos = dict.fromkeys(key.split("/")[0] for key in ids)
        lines.append(f"{name} · {', '.join(repos)}")
    return "\n".join(lines)


class PatchPicker(QWidget):
    changed = Signal()

    def __init__(self, output, available, candidates=(), *, fix_sets, compatibility, precision=()):
        super().__init__()
        self.output = output
        self.available = {patch_id(name): "performance" for name in available}
        self.available.update({patch_id(name): "candidate" for name in candidates})
        self.available.update({patch_id(name): "precision" for name in precision})
        self.original = []
        self.snapshot = None
        self.locked = False
        layout = QVBoxLayout(self)
        intro = QLabel(
            "The standard build includes validated fixes. Select candidate fixes, performance "
            "experiments and precision patches in application order for one isolated build."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)
        self.fix_sets = fix_sets
        self.compatibility = dict(compatibility)
        self.standard = QPushButton()
        self.standard.setAutoDefault(False)
        self.standard.setCheckable(True)
        layout.addWidget(self.standard)
        self.standard_list = QListWidget()
        self.standard_list.setAccessibleName("Standard fixes managed by bootstrap")
        self.standard_list.setMaximumHeight(144)
        self.standard_list.hide()
        self.standard.toggled.connect(self.standard_list.setVisible)
        layout.addWidget(self.standard_list)
        self.standard_stack = None
        self.set_frontend("xla")
        self.sets = QListWidget()
        self.sets.setAccessibleName("Optional patches in application order")
        layout.addWidget(self.sets, 1)
        actions = QHBoxLayout()
        layout.addLayout(actions)
        self.kind = QComboBox()
        self.kind.setAccessibleName("New patch category")
        self.kind.addItem("Performance experiment", "performance")
        self.kind.addItem("Candidate fix", "candidate")
        self.kind.addItem("Precision patch", "precision")
        actions.addWidget(self.kind)
        self.add = self.button(actions, "Add patch…", self.import_patch)
        self.local = self.button(actions, "Use local files", self.use_local)
        self.up = self.button(actions, "Move up", lambda: self.reorder(-1))
        self.down = self.button(actions, "Move down", lambda: self.reorder(1))
        self.remove = self.button(actions, "Remove", self.uncheck)
        self.remove.setToolTip("Omit this patch set from the suite. Keep the source files.")
        actions.addStretch()
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        layout.addWidget(QLabel("Patch diff"))
        self.preview = QPlainTextEdit()
        self.preview.setAccessibleName("Patch diff")
        self.preview.setReadOnly(True)
        self.preview.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        layout.addWidget(self.preview, 2)
        self.sets.itemChanged.connect(self.refresh)
        self.sets.currentRowChanged.connect(self.refresh)

    def set_frontend(self, stack):
        from profiler.patches import DEPENDENCIES

        if self.standard_stack != stack:
            self.standard_stack = stack
            groups = self.fix_sets.get(stack, {})
            self.standard.setText(f"Standard fixes ({len(groups)}) · managed by bootstrap")
            self.standard.setToolTip(fix_summary(groups))
            self.standard.setVisible(bool(groups))
            if not groups:
                self.standard.setChecked(False)
            self.standard_list.clear()
            for name, ids in groups.items():
                item = QListWidgetItem(name, self.standard_list)
                item.setToolTip("\n".join(ids))
        if hasattr(self, "sets"):
            self.kind.setEnabled(not self.locked)
            self.sets.blockSignals(True)
            for row in range(self.sets.count()):
                item = self.sets.item(row)
                name = item.data(Qt.ItemDataRole.UserRole)
                excluded = self.compatibility.get(name, {})
                reason = excluded.get(stack)
                hint = reason or "Eligible: " + ", ".join(
                    f for f in ("xla", "crank") if f not in excluded
                )
                if required := DEPENDENCIES.get(name):
                    hint += f"\nSelect {required} first."
                item.setToolTip(hint)
                item.setHidden(bool(reason) and item.checkState() != Qt.CheckState.Checked)
            self.sets.blockSignals(False)
            if self.sets.currentItem() and self.sets.currentItem().isHidden():
                self.sets.setCurrentRow(
                    next(
                        (i for i in range(self.sets.count()) if not self.sets.item(i).isHidden()),
                        -1,
                    )
                )

    @staticmethod
    def button(layout, label, action):
        button = QPushButton(label)
        button.setAutoDefault(False)
        button.clicked.connect(action)
        layout.addWidget(button)
        return button

    def add_set(self, name, kind, checked):
        item = QListWidgetItem(patch_label(name, kind) if kind else f"Saved set · {name}")
        item.setData(Qt.ItemDataRole.UserRole, name)
        item.setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
        if self.locked:
            item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsUserCheckable)
        self.sets.addItem(item)
        return item

    def populate(self, suite, profiles=()):
        from profiler.optimizations import SNAPSHOT_OPTIONS

        self.original = suite.get("performance_patches", [])
        self.snapshot = suite.get("patch_snapshot")
        self.saved_options = sorted(
            {
                f"{key}={profile.optimizations[key]}"
                for profile in profiles
                for key in SNAPSHOT_OPTIONS
                if key in profile.optimizations
            }
        )
        self.saved_kinds = {}
        self.locked = bool(suite.get("retry_of"))
        self.sets.blockSignals(True)
        self.sets.clear()
        for name in dict.fromkeys([*self.original, *self.available]):
            self.add_set(name, self.available.get(name), name in self.original)
        self.sets.setCurrentRow(0)
        self.sets.blockSignals(False)
        self.refresh()

    def configuration(self):
        names = [
            self.sets.item(i).data(Qt.ItemDataRole.UserRole)
            for i in range(self.sets.count())
            if self.sets.item(i).checkState() == Qt.CheckState.Checked
        ]
        result = {"performance_patches": names} if names else {}
        if self.snapshot and names == self.original:
            result["patch_snapshot"] = self.snapshot
        return result

    def reorder(self, offset):
        index = self.sets.currentRow()
        self.sets.insertItem(index + offset, self.sets.takeItem(index))
        self.sets.setCurrentRow(index + offset)

    def uncheck(self):
        self.sets.currentItem().setCheckState(Qt.CheckState.Unchecked)

    def use_local(self):
        self.snapshot = None
        self.refresh()

    def refresh(self):
        from profiler.patches import read_series

        row = self.sets.currentRow()
        item = self.sets.currentItem()
        config = self.configuration()
        names = config.get("performance_patches", [])
        self.add.setEnabled(not self.locked)
        self.kind.setEnabled(not self.locked)
        self.local.setVisible(not self.locked and "patch_snapshot" in config)
        self.local.setEnabled(all(patch_id(key) in self.available for key in names))
        self.local.setToolTip(
            "Replace the saved snapshot with the current local patch sets."
            if self.local.isEnabled()
            else "One or more saved sets are retired or unavailable locally. Keep the saved snapshot."
        )
        self.up.setEnabled(not self.locked and row > 0)
        self.down.setEnabled(not self.locked and 0 <= row < self.sets.count() - 1)
        name = item.data(Qt.ItemDataRole.UserRole) if item else None
        self.remove.setEnabled(not self.locked and name in names)
        text = ""
        if item:
            preview = config if name in names else {"performance_patches": [name]}
            try:
                kinds = {}
                _, files = read_series(preview, self.output, kinds=kinds)
                if "patch_snapshot" in preview:
                    self.saved_kinds = kinds
                text = "\n".join(
                    f"{path}\n\n{contents.decode(errors='replace')}"
                    for path, contents in files.items()
                    if path.startswith(name + "/")
                )
            except (ValueError, OSError, KeyError, TypeError) as exc:
                text = str(exc)
        self.preview.setPlainText(text)

        # A saved set can have moved categories since the capture. Editing
        # the selection or choosing local files switches back to today's labels.
        saved = self.saved_kinds if "patch_snapshot" in config else {}
        self.sets.blockSignals(True)
        for i in range(self.sets.count()):
            entry = self.sets.item(i)
            key = entry.data(Qt.ItemDataRole.UserRole)
            kind = saved.get(key, self.available.get(key))
            entry.setText(patch_label(key, kind) if kind else f"Saved set · {key}")
        self.sets.blockSignals(False)
        if "patch_snapshot" in config:
            message = "Patched build · Saved patches · " + self.snapshot["sha256"][:12]
            if self.saved_options:
                message += " · " + ", ".join(self.saved_options)
        elif names:
            message = "Patched build · " + " → ".join(
                self.sets.item(i).text()
                for i in range(self.sets.count())
                if self.sets.item(i).checkState() == Qt.CheckState.Checked
            )
        else:
            message = "Standard build · No optional patches selected."
        self.status.setText(message)
        self.changed.emit()

    def import_patch(self):
        from pathlib import Path

        from profiler.patches import import_patch, libraries, patch_catalog

        path, _ = QFileDialog.getOpenFileName(
            self, "Choose a trusted patch", "", "Git patches (*.patch *.diff)"
        )
        if not path:
            return
        crank = self.standard_stack == "crank"
        repo, ok = QInputDialog.getItem(
            self,
            "Add patch",
            "Target repository",
            CRANK_REPOS if crank else (*CRANK_REPOS, "tt-xla"),
            0,
            False,
        )
        if not ok:
            return
        kind = self.kind.currentData()
        name, ok = QInputDialog.getText(
            self,
            "Add patch",
            f"Copy to patches/{libraries()[kind].name}/ under a new set name:",
            text=Path(path).stem,
        )
        if not ok:
            return
        try:
            import_patch(name, repo, Path(path), kind=kind, frontend=self.standard_stack)
        except (ValueError, OSError) as exc:
            QMessageBox.warning(self, "Cannot import patch", str(exc))
            return
        name = patch_id(name)
        self.compatibility[name] = patch_catalog()["patch_compatibility"][name]
        self.available[name] = kind
        item = self.add_set(name, kind, True)
        self.sets.setCurrentItem(item)
