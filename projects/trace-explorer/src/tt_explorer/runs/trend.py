"""Selectable median history for one model in the Runs dashboard."""

from html import escape

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFontMetrics, QPainter, QPen
from PySide6.QtWidgets import QMenu, QToolTip, QWidget

from tt_explorer.analysis.trends import history_workload, series
from tt_explorer.ui.formatting import value
from tt_explorer.ui.style import BG, BLUE, BRIGHT, CONTROL, ERROR, SUB, TEAL, font, tint
from tt_trace.benchmarks import METRICS


class Trend(QWidget):
    picked = Signal(object)

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(126)
        self.setMaximumHeight(155)
        self.setMouseTracking(True)
        self.setAccessibleName("Run history")
        self.points = []
        self.locations = {}
        self.labels = {}
        self.selected_index = self.hover = None
        self.limits = None

    def plot(self, entries, model, phase, key, selected, grouped=True, *, baseline=None):
        self.clear_hover()
        self.model = model
        self.phase = phase
        self.key = key
        self.metric_label, self.unit = METRICS[key]
        self.points = []
        self.selected_index = None
        self.groups = series(entries, model, phase, key, grouped, baseline=baseline)
        self.by_path = {entry.path: point for point in self.groups for entry in point.entries}
        if selected and model in selected.models:
            target = history_workload(selected.models[model][1])
            self.groups = [point for point in self.groups if point.workload_id == target]
        for point in self.groups:
            entry = next(
                (e for e in point.entries if selected and e.path == selected.path),
                point.entries[-1],
            )
            meta = entry.models[model][1]
            ok = (
                meta.get("numeric_pass") is True
                and meta.get("status") == "completed"
                and not meta.get("source_changed")
            )
            if selected and entry.path == selected.path:
                self.selected_index = len(self.points)
            self.points.append((entry, point.value, ok))
        known = [v for group in self.groups for v in group.values]
        self.limits = (min(known), max(known)) if known else None
        self.layout_points()
        self.setAccessibleDescription(
            self.details(self.selected_index) if self.selected_index is not None else ""
        )
        self.update()

    def revision(self, index):
        entry = self.points[index][0]
        repos = entry.provenance(self.model).get("repositories", {})
        rev = repos.get("workbench", repos.get("tt-metal", {}))
        count = len(self.groups[index].entries)
        return (
            (rev.get("commit") or entry.date)[:8]
            + ("*" if rev.get("dirty") else "")
            + (f" ×{count}" if count > 1 else "")
        )

    def reading(self, index):
        sample = self.points[index][1]
        return f"{value(sample)} {self.unit}" if sample is not None else "No measurement"

    def details(self, index):
        entry, _, ok = self.points[index]
        meta = entry.models[self.model][1]
        status = "Passed" if ok else (meta.get("status") or "Unknown").capitalize()
        if meta.get("source_changed"):
            status = "Source changed"
        elif status == "Completed":
            status = "Mismatch" if meta.get("numeric_pass") is False else "Unchecked"
        point = self.groups[index]
        info = entry.provenance(self.model)
        revisions = " · ".join(
            f"{k} {v.get('commit', '')[:8]}" for k, v in info.get("repositories", {}).items()
        )
        extra = [
            revisions,
            entry.patch_label,
            entry.tier or entry.label,
            (
                f"{meta.get('frontend', meta.get('backend', ''))} · {meta.get('backward', '')} · "
                f"{meta.get('precision', '')} · O{meta.get('optimizations', {}).get('optimization_level', '?')}"
            ),
        ]
        if len(point.entries) > 1:
            extra.extend(
                [
                    f"Median of {len(point.entries)} medians · {value(min(point.values))}–{value(max(point.values))} {self.unit}",
                    f"{point.entries[0].date} – {point.entries[-1].date} · Click to choose a capture",
                ]
            )
        if point.reasons:
            extra.append("Excluded from grouping: " + ", ".join(point.reasons))
        if (delta := point.change(point.previous_value)) is not None:
            extra.append(
                f"Previous {point.previous_revision[:8]} · {value(point.previous_value)} {self.unit} · {delta:+.2f}%"
            )
        if (delta := point.change(point.baseline_value)) is not None:
            extra.append(f"Baseline · {value(point.baseline_value)} {self.unit} · {delta:+.2f}%")
        return (
            f"{entry.title} · {entry.date}\n{meta.get('run_id') or entry.path.name}\n"
            f"{self.model} · {self.phase} · {self.metric_label}: {self.reading(index)}\n"
            f"{self.revision(index)} · {status}\n" + "\n".join(filter(None, extra))
        )

    def resizeEvent(self, event):
        self.clear_hover()
        self.layout_points()
        super().resizeEvent(event)

    def layout_points(self):
        """Share one set of coordinates between painting and mouse picking."""
        self.locations = {}
        self.labels = {}
        if not self.points:
            return
        lo, hi = self.limits or (0, 0)
        fm = QFontMetrics(font(12, True, mono=True))
        width = (
            fm.horizontalAdvance(
                "00000000* ×99" if any(len(p.entries) > 1 for p in self.groups) else "00000000*"
            )
            + 14
        )
        self.top = fm.height() + 21
        self.bottom = self.height() - fm.height() - 20
        left = max(width, self.fontMetrics().horizontalAdvance(value(hi)) + 24)
        right = max(left, self.width() - width / 2 - 8)
        self.spacing = (right - left) / max(len(self.points) - 1, 1)
        if len(self.points) == 1:
            left = (left + right) / 2
        for i, (_, sample, _) in enumerate(self.points):
            if sample is None and i != self.selected_index:
                continue
            x = left + i * self.spacing
            if sample is not None:
                fraction = (sample - lo) / (hi - lo) if hi != lo else 0.5
                self.locations[i] = QPointF(x, self.bottom - fraction * (self.bottom - self.top))
            self.labels[i] = QRectF(x - width / 2, self.bottom + 11, width, fm.height() + 6)

        # Reserve the current run's label first, even if this metric has a gap.
        selected = self.labels.get(self.selected_index)
        last_right = 0
        for i, rect in list(self.labels.items()):
            if i == self.selected_index:
                continue
            if rect.left() < last_right or (
                selected and rect.intersects(selected.adjusted(-5, 0, 5, 0))
            ):
                del self.labels[i]
            else:
                last_right = rect.right() + 5

    def hit(self, pos):
        best, nearest = None, 10**2
        for i, point in self.locations.items():
            delta = point - pos
            distance = QPointF.dotProduct(delta, delta)
            if distance <= nearest:
                best, nearest = i, distance
        return best

    def clear_hover(self):
        if self.hover is not None:
            self.hover = None
            self.unsetCursor()
            QToolTip.hideText()
            self.update()

    def leaveEvent(self, event):
        self.clear_hover()

    def mouseMoveEvent(self, event):
        index = self.hit(event.position())
        if index is None:
            self.clear_hover()
        elif self.hover != index:
            self.hover = index
            self.setCursor(Qt.CursorShape.PointingHandCursor)
            text = escape(self.details(index)).replace("\n", "<br>")
            QToolTip.showText(event.globalPosition().toPoint(), f"<qt>{text}</qt>", self)
            self.update()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            index = self.hit(event.position())
            if index is not None:
                group = self.groups[index]
                if len(group.entries) > 1:
                    menu = QMenu(self)
                    for entry, sample in zip(group.entries, group.values, strict=True):
                        menu.addAction(
                            f"{entry.path.name} · {value(sample)} {self.unit}",
                            lambda checked=False, path=entry.path: self.picked.emit(path),
                        )
                    menu.aboutToHide.connect(menu.deleteLater)
                    menu.popup(event.globalPosition().toPoint())
                    return
                self.picked.emit(self.points[index][0].path)
                return
        super().mousePressEvent(event)

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(BG))
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        center = Qt.AlignmentFlag.AlignCenter
        selected = self.labels.get(self.selected_index)
        if selected:
            x = selected.center().x()
            width = max(16, min(54, self.spacing * 0.8))
            p.fillRect(QRectF(x - width / 2, 0, width, self.height()), tint(BLUE, 37))
            p.setPen(QPen(tint(BLUE, 164), 1, Qt.PenStyle.DashLine))
            p.drawLine(QPointF(x, 0), QPointF(x, selected.top()))
        p.setPen(QColor(SUB))
        if self.limits:
            lo, hi = self.limits
            p.drawText(
                12, self.top + 4 if hi != lo else (self.top + self.bottom) // 2 + 4, value(hi)
            )
            if hi != lo:
                p.drawText(12, self.bottom + 4, value(lo))
        else:
            p.drawText(self.rect(), center, "No measured samples for this selection")

        if self.limits and hi > lo:
            p.setPen(QPen(QColor(SUB), 1))
            for i, point in self.locations.items():
                samples = self.groups[i].values
                if len(samples) > 1:
                    scale = (self.bottom - self.top) / (hi - lo)
                    start = self.bottom - (min(samples) - lo) * scale
                    end = self.bottom - (max(samples) - lo) * scale
                    p.drawLine(QPointF(point.x(), start), QPointF(point.x(), end))
        p.setPen(QPen(QColor(BLUE), 2))
        for i, point in self.locations.items():
            if (
                i - 1 in self.locations
                and not self.groups[i - 1].reasons
                and not self.groups[i].reasons
                and self.groups[i - 1].series_id == self.groups[i].series_id
            ):
                p.drawLine(self.locations[i - 1], point)
        for i, point in self.locations.items():
            color = QColor(self.point_color(i))
            p.setPen(QPen(color, 2))
            p.drawEllipse(point, 3, 3)
        if self.hover is not None:
            p.setPen(QPen(QColor(BRIGHT), 1))
            p.drawEllipse(self.locations[self.hover], 7, 7)

        p.setFont(font(12, mono=True))
        p.setPen(QColor(SUB))
        for i, rect in self.labels.items():
            if i != self.selected_index:
                p.drawText(rect, center, self.revision(i))
        if not selected:
            return
        i = self.selected_index
        point = self.locations.get(i)
        if point is not None:
            p.setBrush(QColor(self.point_color(i)))
            p.setPen(QPen(QColor(BRIGHT), 2))
            p.drawEllipse(point, 6, 6)

        p.setFont(font(12, True, mono=True))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(tint(BLUE, 90))
        p.drawRoundedRect(selected, 4, 4)
        p.setPen(QColor(BRIGHT))
        p.drawText(selected, center, self.revision(i))

        text = self.reading(i)
        group = self.groups[i]
        if (delta := group.change(group.previous_value)) is not None:
            text += f"   ·   previous {delta:+.2f}%"
        if (delta := group.change(group.baseline_value)) is not None:
            text += f"   ·   baseline {delta:+.2f}%"
        p.setFont(font(12, True))
        text = p.fontMetrics().elidedText(
            text, Qt.TextElideMode.ElideRight, max(0, self.width() - 20)
        )
        width = p.fontMetrics().horizontalAdvance(text) + 16
        height = p.fontMetrics().height() + 6
        left = max(4, min(x - width / 2, self.width() - width - 4))
        # Keep the badge above the plot so adjacent points remain visible and clickable.
        badge = QRectF(left, 4, width, height)
        p.setBrush(QColor(CONTROL))
        p.setPen(QPen(QColor(BLUE), 1))
        p.drawRoundedRect(badge, 4, 4)
        p.setPen(QColor(BRIGHT))
        p.drawText(badge, center, text)

    def point_color(self, index):
        if not self.points[index][2]:
            return ERROR
        group = self.groups[index]
        delta = group.change(group.previous_value)
        if delta is not None and self.key != "core_pct":
            return ERROR if delta > 0 else TEAL if delta < 0 else BLUE
        return TEAL
