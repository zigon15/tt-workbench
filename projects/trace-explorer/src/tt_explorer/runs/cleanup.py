"""Read-only capture storage review for the Runs dashboard."""

from PySide6.QtCore import Qt, QThread
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
)

from tt_explorer.analysis.operations import size_text
from tt_trace.cleanup import cleanup_report
from tt_trace.layout import read_stores


class ReviewJob(QThread):
    def __init__(self, store, days, keep):
        super().__init__()
        self.store, self.days, self.keep = store, days, keep
        self.report = self.error = None

    def run(self):
        try:
            self.report = cleanup_report(
                self.store, self.days, self.keep, cancelled=self.isInterruptionRequested
            )
        except Exception as exc:  # noqa: BLE001 - report the scan error on the GUI thread
            self.error = str(exc)


class CleanupDialog(QDialog):
    def __init__(self, page):
        super().__init__(page)
        self.setWindowTitle("Review storage")
        self.resize(1050, 620)
        self.keep = tuple(filter(None, (page.pinned, page.baseline.currentData())))
        self.job = None
        layout = QVBoxLayout(self)
        top = QHBoxLayout()
        layout.addLayout(top)
        self.store = QComboBox()
        self.store.setAccessibleName("Capture store")
        for path in read_stores(page.host.output):
            self.store.addItem(path.name, path)
        self.days = QSpinBox()
        self.days.setRange(0, 36500)
        self.days.setValue(7)
        self.days.setPrefix("Minimum age: ")
        self.days.setSuffix(" days")
        self.refresh = QPushButton("Scan")
        self.refresh.clicked.connect(self.scan)
        self.scope = QComboBox()
        self.scope.setAccessibleName("Archive decision")
        self.scope.addItems(
            ["All captures", "Eligible", "Inspect", "Keep", "Unavailable", "Archived"]
        )
        self.scope.currentIndexChanged.connect(self.filter)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Find ID, patch, status or reason…")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self.filter)
        for widget in (self.store, self.days, self.refresh, self.scope, self.search):
            top.addWidget(widget)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.summary)
        self.table = QTreeWidget()
        self.table.setRootIsDecorated(False)
        self.table.setAlternatingRowColors(True)
        self.table.setHeaderLabels(
            ["Decision", "On disk", "Removable¹", "Category", "Status", "Capture ID"]
        )
        self.table.currentItemChanged.connect(self.details)
        layout.addWidget(self.table)
        self.reason = QLabel()
        self.reason.setTextFormat(Qt.TextFormat.PlainText)
        self.reason.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.reason.setWordWrap(True)
        layout.addWidget(self.reason)
        bottom = QHBoxLayout()
        layout.addLayout(bottom)
        bottom.addWidget(
            QLabel(
                "¹ Upper bound before compression. Inspect requires manual review and is excluded from Eligible."
            ),
            1,
        )
        self.copy = QPushButton("Copy capture ID")
        self.copy.clicked.connect(
            lambda: QApplication.clipboard().setText(self.table.currentItem().text(5))
        )
        bottom.addWidget(self.copy)
        close = QPushButton("Close")
        close.clicked.connect(self.reject)
        bottom.addWidget(close)
        self.scan()

    def scan(self):
        self.table.clear()
        self.details(None)
        self.summary.setText("Reading capture sizes and checking references…")
        for widget in (self.store, self.days, self.refresh):
            widget.setDisabled(True)
        self.job = ReviewJob(self.store.currentData(), self.days.value(), self.keep)
        self.job.finished.connect(self.loaded)
        self.job.start()

    def loaded(self):
        job, self.job = self.job, None
        job.deleteLater()
        for widget in (self.store, self.days, self.refresh):
            widget.setEnabled(True)
        if job.error:
            self.summary.setText(job.error)
            return
        report = job.report
        counts = " · ".join(f"{key}: {v['captures']}" for key, v in report["totals"].items())
        amount = report["totals"].get("Eligible", {}).get("removable_bytes", 0)
        self.summary.setText(
            f"{job.store} · {job.days} days · {counts} · Eligible: up to {size_text(amount)}\n"
            f"Host RAM: {report['rss_overruns']} over reservation, {report['rss_unknown']} missing peak or reservation."
        )
        for row in report["captures"]:
            item = QTreeWidgetItem(
                self.table,
                [
                    row["decision"],
                    size_text(row["size_bytes"]),
                    size_text(row["removable_bytes"]),
                    row["category"],
                    row["status"] or "unknown",
                    row["id"],
                ],
            )
            text = "; ".join([*row["notes"], *row["reasons"]])
            if row["rss_overrun"]:
                text += f" · Peak RSS {size_text(row['peak_host_rss_bytes'])} exceeded {row['reservation_gib']:.2f} GiB reserved"
            item.setData(0, Qt.ItemDataRole.UserRole, text)
            item.setToolTip(5, row["id"])
        self.filter()

    def filter(self):
        terms = self.search.text().casefold().split()
        first = None
        for i in range(self.table.topLevelItemCount()):
            item = self.table.topLevelItem(i)
            text = (
                " ".join(item.text(c) for c in range(6))
                + " "
                + item.data(0, Qt.ItemDataRole.UserRole)
            )
            hide = self.scope.currentIndex() > 0 and self.scope.currentText() != item.text(0)
            item.setHidden(hide or any(term not in text.casefold() for term in terms))
            if first is None and not item.isHidden():
                first = item
        self.table.setCurrentItem(first)

    def details(self, item):
        self.copy.setEnabled(item is not None)
        self.reason.setText(item.data(0, Qt.ItemDataRole.UserRole) if item else "")

    def done(self, result):
        if self.job:
            self.job.requestInterruption()
            self.job.wait()
        super().done(result)
