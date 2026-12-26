"""File menu and saved capture actions."""

import json
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QMenu,
    QPlainTextEdit,
    QToolButton,
    QVBoxLayout,
)


class FileMenu(QToolButton):
    def __init__(self, host, controller):
        super().__init__(host)
        self.host = host
        self.controller = controller
        self.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.setObjectName("fileMenu")
        self.setText(" File ▾ ")
        self.setAccessibleName("File")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        menu = QMenu(self)
        self.saved = QMenu("Saved runs", menu)
        self.saved.aboutToShow.connect(self.populate_runs)
        menu.aboutToShow.connect(self.populate_menu)
        self.setMenu(menu)

    def populate_runs(self):
        self.saved.clear()
        for path, title in self.host.saved_runs.items():
            entry = self.saved.addAction(title.replace("&", "&&"))
            entry.setCheckable(True)
            entry.setChecked(self.host.run is not None and path == self.host.run.path)
            entry.triggered.connect(lambda _, folder=path: self.host.select_run(folder))

    def populate_menu(self):
        menu = self.menu()
        menu.clear()
        if self.controller.action == "capture":
            menu.addAction("Cancel capture", self.controller.cancel).setEnabled(
                not self.controller.cancelled
            )
            return
        menu.addAction("Runs", self.host.show_runs)
        for title, action in [
            ("New profile…\tCtrl+N", "new"),
            ("Duplicate and edit…", "duplicate"),
            ("Run again", "again"),
        ]:
            entry = menu.addAction(title)
            entry.setEnabled(
                not self.controller.action and (action == "new" or bool(self.host.run))
            )
            entry.triggered.connect(lambda _, key=action: self.controller.configure(key))
        menu.addSeparator()
        menu.addAction("Open run folder…\tCtrl+O", self.host.open_folder)
        self.saved.setEnabled(bool(self.host.saved_runs))
        menu.addMenu(self.saved)
        menu.addAction("Reload runs", lambda: self.host.refresh(self.host.selected_path))
        menu.addSeparator()
        menu.addAction("View configuration…", self.inspect).setEnabled(bool(self.host.run))
        menu.addAction("Compare with…", self.compare).setEnabled(bool(self.host.run))

    def compare(self, baseline=None):
        from tt_explorer.views.compare_dialog import CompareDialog

        dialog = CompareDialog(self.host, baseline if isinstance(baseline, Path) else None)
        dialog.exec()
        dialog.deleteLater()

    def inspect(self):
        dialog = QDialog(self.host)
        dialog.setWindowTitle("Run configuration")
        dialog.resize(540, 500)
        layout = QVBoxLayout(dialog)
        text = QPlainTextEdit(json.dumps(self.host.run.meta, indent=2))
        text.setReadOnly(True)
        layout.addWidget(text)
        dialog.exec()
        dialog.deleteLater()
