"""Custom PySide6 widgets: Risk Gauge, Module Bars, Rolling Timeline Chart, Screen Region Selector."""

from __future__ import annotations

from collections import deque
from typing import Optional

from PySide6.QtCore import QPoint, QRect, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QVBoxLayout,
    QWidget,
)


def risk_color(score: Optional[float], level_text: str = "") -> QColor:
    if "INSUFFICIENT" in level_text or "NO FACE" in level_text or score is None:
        return QColor("#94A3B8")
    if score >= 65.0:
        return QColor("#EF4444")  # Red - Likely Manipulated
    if score >= 38.0:
        return QColor("#F59E0B")  # Amber - Suspicious
    return QColor("#10B981")      # Emerald - Likely Authentic


class ModuleScoreBar(QWidget):
    """Labeled metric bar for a single detection module."""

    def __init__(self, title: str, subtitle: str = "", parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(46)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 2)
        layout.setSpacing(2)

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        self.lbl_title = QLabel(title)
        self.lbl_title.setStyleSheet("color: #E2E8F0; font-weight: 600; font-size: 12px;")
        self.lbl_value = QLabel("-- / 100")
        self.lbl_value.setStyleSheet("color: #94A3B8; font-weight: 700; font-size: 12px;")
        self.lbl_value.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        header.addWidget(self.lbl_title)
        header.addStretch()
        header.addWidget(self.lbl_value)
        layout.addLayout(header)

        if subtitle:
            self.lbl_sub = QLabel(subtitle)
            self.lbl_sub.setStyleSheet("color: #64748B; font-size: 10px;")
            layout.addWidget(self.lbl_sub)

        self.bar = QProgressBar()
        self.bar.setRange(0, 100)
        self.bar.setValue(0)
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(8)
        self._apply_bar_color("#475569")
        layout.addWidget(self.bar)

    def _apply_bar_color(self, hex_color: str) -> None:
        self.bar.setStyleSheet(
            f"""
            QProgressBar {{
                background-color: #1E293B;
                border: none;
                border-radius: 4px;
            }}
            QProgressBar::chunk {{
                background-color: {hex_color};
                border-radius: 4px;
            }}
            """
        )

    def update_score(self, score: Optional[float], latency_ms: float = 0.0) -> None:
        if score is None:
            self.bar.setValue(0)
            self.lbl_value.setText("IDLE / WARMUP")
            self.lbl_value.setStyleSheet("color: #64748B; font-weight: 600; font-size: 11px;")
            self._apply_bar_color("#475569")
            return

        val = int(round(max(0.0, min(100.0, score))))
        self.bar.setValue(val)
        col = risk_color(score).name()
        lat_str = f" ({latency_ms:.0f}ms)" if latency_ms > 0.1 else ""
        self.lbl_value.setText(f"{val}/100{lat_str}")
        self.lbl_value.setStyleSheet(f"color: {col}; font-weight: 700; font-size: 12px;")
        self._apply_bar_color(col)


class RollingRiskChart(QWidget):
    """Lightweight real-time risk score history chart (last 120 analyzed frames)."""

    def __init__(self, max_points: int = 120, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._points: deque[Optional[float]] = deque(maxlen=max_points)
        self.setMinimumHeight(95)

    def push(self, score: Optional[float]) -> None:
        self._points.append(score)
        self.update()

    def clear(self) -> None:
        self._points.clear()
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        rect = self.rect()

        # Background
        painter.fillRect(rect, QColor("#0F172A"))
        painter.setPen(QPen(QColor("#1E293B"), 1))
        painter.drawRoundedRect(rect.adjusted(0, 0, -1, -1), 6, 6)

        pad_l, pad_r, pad_t, pad_b = 8, 8, 10, 10
        w = max(1, rect.width() - pad_l - pad_r)
        h = max(1, rect.height() - pad_t - pad_b)

        # Threshold guide lines (38 = Suspicious, 65 = Manipulated)
        for thr, col in ((65.0, "#7F1D1D"), (38.0, "#78350F")):
            y = pad_t + h * (1.0 - thr / 100.0)
            pen = QPen(QColor(col), 1, Qt.DashLine)
            painter.setPen(pen)
            painter.drawLine(int(pad_l), int(y), int(pad_l + w), int(y))

        if len(self._points) < 2:
            painter.setPen(QColor("#475569"))
            painter.setFont(QFont("Segoe UI", 9))
            painter.drawText(rect, Qt.AlignCenter, "Risk Timeline (Waiting for frames...)")
            return

        path = QPainterPath()
        started = False
        n = max(1, self._points.maxlen - 1)
        last_val: Optional[float] = None

        for i, val in enumerate(self._points):
            if val is None:
                started = False
                continue
            x = pad_l + (i / n) * w
            y = pad_t + h * (1.0 - max(0.0, min(100.0, val)) / 100.0)
            if not started:
                path.moveTo(x, y)
                started = True
            else:
                path.lineTo(x, y)
            last_val = val

        line_col = risk_color(last_val)
        painter.setPen(QPen(line_col, 2.2))
        painter.drawPath(path)


class ScreenRegionSelector(QWidget):
    """Fullscreen translucent drag-to-select overlay for live Zoom/Meet/TikTok screen capture."""

    region_selected = Signal(dict)

    def __init__(self) -> None:
        super().__init__(None)
        self.setWindowFlags(Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setCursor(Qt.CrossCursor)

        screen = QApplication.primaryScreen()
        geo = screen.geometry()
        self.setGeometry(geo)
        self._dpr = screen.devicePixelRatio()

        self._origin: Optional[QPoint] = None
        self._current: Optional[QPoint] = None

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(10, 15, 28, 120))

        painter.setPen(QColor("#F8FAFC"))
        painter.setFont(QFont("Segoe UI", 14, QFont.Bold))
        painter.drawText(
            QRectF(0, 24, self.width(), 40),
            Qt.AlignCenter,
            "Drag a box around the Video Call / Browser window (ESC to cancel)",
        )

        if self._origin and self._current:
            sel = QRect(self._origin, self._current).normalized()
            painter.fillRect(sel, QColor(56, 189, 248, 35))
            painter.setPen(QPen(QColor("#38BDF8"), 2))
            painter.drawRect(sel)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            self._origin = event.position().toPoint()
            self._current = self._origin
            self.update()

    def mouseMoveEvent(self, event) -> None:
        if self._origin is not None:
            self._current = event.position().toPoint()
            self.update()

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.LeftButton and self._origin and self._current:
            sel = QRect(self._origin, self._current).normalized()
            self.close()
            if sel.width() >= 80 and sel.height() >= 80:
                region = {
                    "left": int(sel.x() * self._dpr),
                    "top": int(sel.y() * self._dpr),
                    "width": int(sel.width() * self._dpr),
                    "height": int(sel.height() * self._dpr),
                }
                self.region_selected.emit(region)

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key_Escape:
            self.close()
