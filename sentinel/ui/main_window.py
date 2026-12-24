"""Thread 3: Sentinel Real-Time Deepfake Detection Dashboard (PySide6)."""

from __future__ import annotations

import os
import threading
from typing import Optional

import cv2
import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QImage, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from config import SentinelConfig
from sentinel.capture import CameraInfo, list_camera_devices
from sentinel.engine import SentinelEngine
from sentinel.report_card import build_structured_indicators
from sentinel.types import FrameAnalysis, RiskLevel, SourceType
from sentinel.ui.widgets import (
    ModuleScoreBar,
    RollingRiskChart,
    ScreenRegionSelector,
    risk_color,
)


DARK_STYLE = """
QMainWindow, QWidget {
    background-color: #0B1120;
    color: #E2E8F0;
    font-family: "Segoe UI", sans-serif;
}
QFrame#Card {
    background-color: #111827;
    border: 1px solid #1E293B;
    border-radius: 10px;
}
QPushButton {
    background-color: #1E293B;
    color: #F1F5F9;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 7px 12px;
    font-weight: 600;
    font-size: 12px;
}
QPushButton:hover {
    background-color: #334155;
}
QPushButton:disabled {
    background-color: #0F172A;
    color: #475569;
    border-color: #1E293B;
}
QPushButton#PrimaryBtn {
    background-color: #0284C7;
    border-color: #0EA5E9;
    color: #FFFFFF;
}
QPushButton#PrimaryBtn:hover {
    background-color: #0369A1;
}
QPushButton#DangerBtn {
    background-color: #B91C1C;
    border-color: #EF4444;
    color: #FFFFFF;
}
QPushButton#DangerBtn:hover {
    background-color: #991B1B;
}
QPushButton#AccentBtn {
    background-color: #4F46E5;
    border-color: #6366F1;
    color: #FFFFFF;
}
QPushButton#AccentBtn:hover {
    background-color: #4338CA;
}
QComboBox {
    background-color: #1E293B;
    color: #F1F5F9;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 5px 10px;
    font-size: 12px;
}
QTextEdit {
    background-color: #0F172A;
    color: #CBD5E1;
    border: 1px solid #1E293B;
    border-radius: 6px;
    font-family: "Consolas", "Segoe UI", monospace;
    font-size: 11px;
}
"""


class SentinelMainWindow(QMainWindow):
    """Main desktop monitoring dashboard for Sentinel."""

    analysis_received = Signal(object)
    status_received = Signal(str)
    model_loaded_signal = Signal(bool, str)

    def __init__(
        self,
        config: Optional[SentinelConfig] = None,
        auto_load_model: bool = True,
    ) -> None:
        super().__init__()
        self.config = config or SentinelConfig()
        self.setWindowTitle("SENTINEL — Real-Time Deepfake & Face-Swap Detection")
        self.resize(1380, 840)
        self.setStyleSheet(DARK_STYLE)

        self._cameras: list[CameraInfo] = []
        self._screen_region: Optional[dict[str, int]] = None
        self._video_path: Optional[str] = None
        self._selector: Optional[ScreenRegionSelector] = None
        self._last_flash_color: Optional[tuple[int, int, int]] = None

        self.engine = SentinelEngine(
            config=self.config,
            on_result=self._on_engine_result,
            on_status=self._on_engine_status,
        )

        self._build_ui()
        self._connect_signals()
        self._refresh_cameras()

        if auto_load_model:
            self._load_model_async(self.config.spatial_model_id)

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        # --- Top Control Bar ---
        top_card = QFrame()
        top_card.setObjectName("Card")
        top_layout = QHBoxLayout(top_card)
        top_layout.setContentsMargins(12, 8, 12, 8)
        top_layout.setSpacing(8)

        brand = QLabel("SENTINEL")
        brand.setStyleSheet("color: #38BDF8; font-size: 17px; font-weight: 800; letter-spacing: 2px;")
        top_layout.addWidget(brand)

        self.lbl_live_badge = QLabel("STANDBY")
        self.lbl_live_badge.setStyleSheet(
            "background-color: #1E293B; color: #94A3B8; padding: 3px 8px; "
            "border-radius: 4px; font-weight: 700; font-size: 11px;"
        )
        top_layout.addWidget(self.lbl_live_badge)
        top_layout.addSpacing(8)

        self.cmb_source = QComboBox()
        self.cmb_source.addItems(["Webcam / Virtual Cam", "Screen Region (Zoom/Meet)", "Video File (.mp4)"])
        self.cmb_source.setMinimumWidth(175)
        top_layout.addWidget(self.cmb_source)

        self.cmb_camera = QComboBox()
        self.cmb_camera.setMinimumWidth(190)
        top_layout.addWidget(self.cmb_camera)

        self.btn_pick_source = QPushButton("Refresh Cams")
        top_layout.addWidget(self.btn_pick_source)

        self.cmb_model = QComboBox()
        self.cmb_model.addItems(self.config.available_models)
        self.cmb_model.setMinimumWidth(240)
        top_layout.addWidget(self.cmb_model)

        self.btn_load_model = QPushButton("Load Model")
        top_layout.addWidget(self.btn_load_model)

        top_layout.addStretch()

        self.btn_start = QPushButton("START MONITOR")
        self.btn_start.setObjectName("PrimaryBtn")
        self.btn_start.setMinimumWidth(130)
        top_layout.addWidget(self.btn_start)

        self.btn_export = QPushButton("Export Report")
        top_layout.addWidget(self.btn_export)

        root.addWidget(top_card)

        # --- Main Body (Left Preview + Right Forensic Panel) ---
        body = QHBoxLayout()
        body.setSpacing(12)

        # Left column: Live preview + Challenge bar + Dataset recorder
        left_col = QVBoxLayout()
        left_col.setSpacing(10)

        self.preview_card = QFrame()
        self.preview_card.setObjectName("Card")
        prev_layout = QVBoxLayout(self.preview_card)
        prev_layout.setContentsMargins(10, 10, 10, 10)
        prev_layout.setSpacing(8)

        self.lbl_video = QLabel("Select a source and click START MONITOR\n\nSupports Webcam, DeepLiveCam Virtual Camera, Live Zoom/Meet Screen Capture, and Video Files")
        self.lbl_video.setAlignment(Qt.AlignCenter)
        self.lbl_video.setMinimumSize(760, 480)
        self.lbl_video.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.lbl_video.setStyleSheet(
            "background-color: #020617; color: #64748B; border-radius: 8px; font-size: 13px;"
        )
        prev_layout.addWidget(self.lbl_video)

        # Illumination flash / challenge banner directly below preview
        self.lbl_challenge_banner = QLabel("Active Challenge: Idle — Click a stress test below to verify liveness against DeepLiveCam")
        self.lbl_challenge_banner.setAlignment(Qt.AlignCenter)
        self.lbl_challenge_banner.setFixedHeight(34)
        self.lbl_challenge_banner.setStyleSheet(
            "background-color: #0F172A; color: #94A3B8; border: 1px solid #1E293B; "
            "border-radius: 6px; font-weight: 600; font-size: 12px;"
        )
        prev_layout.addWidget(self.lbl_challenge_banner)
        left_col.addWidget(self.preview_card, stretch=4)

        # Bottom-left action strip: Active Challenges + Phase 4 Dataset Recorder
        tools_card = QFrame()
        tools_card.setObjectName("Card")
        tools_layout = QHBoxLayout(tools_card)
        tools_layout.setContentsMargins(10, 8, 10, 8)
        tools_layout.setSpacing(8)

        lbl_ch = QLabel("Active Stress Tests:")
        lbl_ch.setStyleSheet("color: #94A3B8; font-weight: 700; font-size: 11px;")
        tools_layout.addWidget(lbl_ch)

        self.btn_ch_illum = QPushButton("Screen Light Test (4.5s)")
        self.btn_ch_illum.setObjectName("AccentBtn")
        self.btn_ch_turn = QPushButton("Head-Turn Stress")
        self.btn_ch_occ = QPushButton("Hand-Occlusion Test")
        tools_layout.addWidget(self.btn_ch_illum)
        tools_layout.addWidget(self.btn_ch_turn)
        tools_layout.addWidget(self.btn_ch_occ)

        tools_layout.addStretch()

        lbl_rec = QLabel("Dataset Recorder:")
        lbl_rec.setStyleSheet("color: #94A3B8; font-weight: 700; font-size: 11px;")
        tools_layout.addWidget(lbl_rec)

        self.btn_rec_real = QPushButton("Rec REAL")
        self.btn_rec_fake = QPushButton("Rec FAKE")
        tools_layout.addWidget(self.btn_rec_real)
        tools_layout.addWidget(self.btn_rec_fake)

        left_col.addWidget(tools_card)
        body.addLayout(left_col, stretch=3)

        # Right column: Detection Status, Risk Score, Module Breakdown, Chart, Telemetry, Evidence Log
        right_col = QVBoxLayout()
        right_col.setSpacing(10)

        # Status & Big Score Card
        score_card = QFrame()
        score_card.setObjectName("Card")
        sc_layout = QVBoxLayout(score_card)
        sc_layout.setContentsMargins(14, 12, 14, 12)
        sc_layout.setSpacing(4)

        lbl_hdr = QLabel("DETECTION STATUS")
        lbl_hdr.setStyleSheet("color: #64748B; font-size: 11px; font-weight: 700; letter-spacing: 1px;")
        sc_layout.addWidget(lbl_hdr)

        self.lbl_status_verdict = QLabel("STANDBY")
        self.lbl_status_verdict.setStyleSheet("color: #94A3B8; font-size: 22px; font-weight: 800;")
        sc_layout.addWidget(self.lbl_status_verdict)

        score_row = QHBoxLayout()
        self.lbl_big_score = QLabel("-- / 100")
        self.lbl_big_score.setStyleSheet("color: #F8FAFC; font-size: 36px; font-weight: 900;")
        score_row.addWidget(self.lbl_big_score)
        score_row.addStretch()

        self.lbl_conf = QLabel("Confidence: --%")
        self.lbl_conf.setStyleSheet("color: #94A3B8; font-size: 12px; font-weight: 600;")
        score_row.addWidget(self.lbl_conf)
        sc_layout.addLayout(score_row)

        lbl_disc = QLabel("Rule-based multi-layer forensic risk score, not a calibrated probability.")
        lbl_disc.setStyleSheet("color: #64748B; font-size: 10px;")
        sc_layout.addWidget(lbl_disc)

        self.lbl_vcam_notice = QLabel("")
        self.lbl_vcam_notice.setStyleSheet(
            "color: #FBBF24; font-size: 11px; font-weight: 600; padding-top: 2px;"
        )
        self.lbl_vcam_notice.hide()
        sc_layout.addWidget(self.lbl_vcam_notice)
        right_col.addWidget(score_card)

        # Module Breakdown Card
        mod_card = QFrame()
        mod_card.setObjectName("Card")
        mod_layout = QVBoxLayout(mod_card)
        mod_layout.setContentsMargins(14, 10, 14, 10)
        mod_layout.setSpacing(4)

        lbl_mod_hdr = QLabel("MODULE ANALYSIS (MULTI-LAYER FUSION)")
        lbl_mod_hdr.setStyleSheet("color: #64748B; font-size: 11px; font-weight: 700; letter-spacing: 1px;")
        mod_layout.addWidget(lbl_mod_hdr)

        self.bar_spatial = ModuleScoreBar("Spatial AI Detector", "SigLIP2 / ViT / ONNX (Head + Portrait Dual-Crop)")
        self.bar_temporal = ModuleScoreBar("Temporal Consistency", "Optical Flow Slip + Texture Flicker + LAB Drift")
        self.bar_frequency = ModuleScoreBar("Frequency & Noise Forensics", "SRM Noise Floor + 2D FFT + DCT + Mask Seam")
        self.bar_scene = ModuleScoreBar("Scene & Blink Physics", "CMOS Background Sensor Noise + Blink + Talking-Head")
        self.bar_liveness = ModuleScoreBar("Active Stress Challenge", "Photometric Light Reflection / Profile / Occlusion")

        mod_layout.addWidget(self.bar_spatial)
        mod_layout.addWidget(self.bar_temporal)
        mod_layout.addWidget(self.bar_frequency)
        mod_layout.addWidget(self.bar_scene)
        mod_layout.addWidget(self.bar_liveness)
        right_col.addWidget(mod_card)

        # Risk Timeline Chart
        chart_card = QFrame()
        chart_card.setObjectName("Card")
        ch_layout = QVBoxLayout(chart_card)
        ch_layout.setContentsMargins(10, 8, 10, 8)
        self.risk_chart = RollingRiskChart(max_points=120)
        ch_layout.addWidget(self.risk_chart)
        right_col.addWidget(chart_card)

        # Performance Telemetry Card (FPS / Latency / GPU)
        perf_card = QFrame()
        perf_card.setObjectName("Card")
        perf_grid = QGridLayout(perf_card)
        perf_grid.setContentsMargins(12, 8, 12, 8)

        self.lbl_fps_val = self._make_metric_cell(perf_grid, 0, 0, "AI FPS")
        self.lbl_lat_val = self._make_metric_cell(perf_grid, 0, 1, "Latency (ms)")
        self.lbl_gpu_val = self._make_metric_cell(perf_grid, 0, 2, "GPU Load")
        self.lbl_vram_val = self._make_metric_cell(perf_grid, 0, 3, "VRAM")
        right_col.addWidget(perf_card)

        # Forensic Findings & Explanations
        log_card = QFrame()
        log_card.setObjectName("Card")
        log_layout = QVBoxLayout(log_card)
        log_layout.setContentsMargins(12, 8, 12, 8)
        log_layout.setSpacing(4)

        lbl_log_hdr = QLabel("FORENSIC FINDINGS & EXPLAINABILITY")
        lbl_log_hdr.setStyleSheet("color: #64748B; font-size: 11px; font-weight: 700; letter-spacing: 1px;")
        log_layout.addWidget(lbl_log_hdr)

        self.txt_findings = QTextEdit()
        self.txt_findings.setReadOnly(True)
        self.txt_findings.setMinimumHeight(110)
        log_layout.addWidget(self.txt_findings)
        right_col.addWidget(log_card, stretch=1)

        body.addLayout(right_col, stretch=2)
        root.addLayout(body, stretch=1)

        # Bottom Status Bar
        self.status_bar_label = QLabel("Ready — Initializing hardware & models...")
        self.status_bar_label.setStyleSheet("color: #64748B; font-size: 11px; padding: 2px 4px;")
        root.addWidget(self.status_bar_label)

    @staticmethod
    def _make_metric_cell(grid: QGridLayout, row: int, col: int, title: str) -> QLabel:
        box = QVBoxLayout()
        box.setSpacing(1)
        val = QLabel("--")
        val.setAlignment(Qt.AlignCenter)
        val.setStyleSheet("color: #38BDF8; font-size: 18px; font-weight: 800;")
        lbl = QLabel(title)
        lbl.setAlignment(Qt.AlignCenter)
        lbl.setStyleSheet("color: #64748B; font-size: 10px; font-weight: 600;")
        box.addWidget(val)
        box.addWidget(lbl)
        wrap = QWidget()
        wrap.setLayout(box)
        grid.addWidget(wrap, row, col)
        return val

    def _connect_signals(self) -> None:
        self.analysis_received.connect(self._render_analysis)
        self.status_received.connect(self._set_status_text)
        self.model_loaded_signal.connect(self._on_model_loaded)

        self.cmb_source.currentIndexChanged.connect(self._on_source_type_changed)
        self.btn_pick_source.clicked.connect(self._on_pick_source)
        self.btn_load_model.clicked.connect(self._on_load_model_clicked)
        self.btn_start.clicked.connect(self._toggle_monitoring)
        self.btn_export.clicked.connect(self._on_export_report)

        self.btn_ch_illum.clicked.connect(lambda: self._trigger_challenge("illumination"))
        self.btn_ch_turn.clicked.connect(lambda: self._trigger_challenge("head_turn"))
        self.btn_ch_occ.clicked.connect(lambda: self._trigger_challenge("occlusion"))

        self.btn_rec_real.clicked.connect(lambda: self._toggle_recording("real"))
        self.btn_rec_fake.clicked.connect(lambda: self._toggle_recording("fake"))

    def _on_engine_result(self, analysis: FrameAnalysis) -> None:
        self.analysis_received.emit(analysis)

    def _on_engine_status(self, msg: str) -> None:
        self.status_received.emit(msg)

    def _set_status_text(self, msg: str) -> None:
        self.status_bar_label.setText(msg)

    def _refresh_cameras(self) -> None:
        self._cameras = list_camera_devices(self.config.virtual_cam_keywords)
        self.cmb_camera.clear()
        for cam in self._cameras:
            tag = " [VIRTUAL CAM]" if cam.is_virtual else ""
            self.cmb_camera.addItem(f"[{cam.index}] {cam.name}{tag}")

    def _on_source_type_changed(self, idx: int) -> None:
        if idx == 0:
            self.cmb_camera.show()
            self.btn_pick_source.setText("Refresh Cams")
        elif idx == 1:
            self.cmb_camera.hide()
            self.btn_pick_source.setText("Select Screen Box")
        else:
            self.cmb_camera.hide()
            self.btn_pick_source.setText("Choose Video...")

    def _on_pick_source(self) -> None:
        idx = self.cmb_source.currentIndex()
        if idx == 0:
            self._refresh_cameras()
            self._set_status_text(f"Found {len(self._cameras)} camera device(s).")
        elif idx == 1:
            self._selector = ScreenRegionSelector()
            self._selector.region_selected.connect(self._on_screen_region_chosen)
            self._selector.show()
        else:
            path, _ = QFileDialog.getOpenFileName(
                self, "Select Video File", "", "Video Files (*.mp4 *.avi *.mkv *.mov *.webm);;All Files (*)"
            )
            if path:
                self._video_path = path
                self._set_status_text(f"Selected video: {path}")

    def _on_screen_region_chosen(self, region: dict) -> None:
        self._screen_region = region
        self._set_status_text(
            f"Screen region set: {region['width']}x{region['height']} at ({region['left']}, {region['top']})"
        )
        if self.engine.is_running:
            self._stop_monitoring()
            self._start_monitoring()

    def _on_load_model_clicked(self) -> None:
        model_id = self.cmb_model.currentText().strip()
        self._load_model_async(model_id, force_hf=True)

    def _load_model_async(self, model_id: str, force_hf: bool = False) -> None:
        self.btn_load_model.setEnabled(False)
        self._set_status_text(f"Loading model: {model_id} (first download may take ~30-60s)...")

        def worker():
            ok = self.engine.load_models(model_id=model_id, force_hf=force_hf)
            self.model_loaded_signal.emit(ok, self.engine.spatial.backend_info)

        threading.Thread(target=worker, daemon=True).start()

    def _on_model_loaded(self, ok: bool, info: str) -> None:
        self.btn_load_model.setEnabled(True)
        if ok:
            self._set_status_text(f"Ready | Spatial Backend: {info} | Tracker: {self.engine.tracker.backend_name}")
        else:
            self._set_status_text(f"Warning: {info} — Temporal & Frequency detectors remain active.")

    def _toggle_monitoring(self) -> None:
        if self.engine.is_running:
            self._stop_monitoring()
        else:
            self._start_monitoring()

    def _start_monitoring(self) -> None:
        idx = self.cmb_source.currentIndex()
        self.risk_chart.clear()
        vcam_warn: Optional[str] = None

        if idx == 0:
            cam_row = max(0, self.cmb_camera.currentIndex())
            cam = self._cameras[cam_row] if cam_row < len(self._cameras) else CameraInfo(0, "Camera 0")
            if cam.is_virtual:
                vcam_warn = f"Virtual camera device active: {cam.name}"
            self.engine.start(
                source_type=SourceType.WEBCAM,
                camera_index=cam.index,
                virtual_cam_warning=vcam_warn,
            )
        elif idx == 1:
            self.engine.start(
                source_type=SourceType.SCREEN,
                screen_region=self._screen_region,
            )
        else:
            if not self._video_path:
                self._on_pick_source()
                if not self._video_path:
                    return
            self.engine.start(
                source_type=SourceType.VIDEO_FILE,
                video_path=self._video_path,
            )

        self.btn_start.setText("STOP MONITOR")
        self.btn_start.setObjectName("DangerBtn")
        self.btn_start.style().unpolish(self.btn_start)
        self.btn_start.style().polish(self.btn_start)
        self.lbl_live_badge.setText("LIVE DETECTION")
        self.lbl_live_badge.setStyleSheet(
            "background-color: #064E3B; color: #34D399; padding: 3px 8px; "
            "border-radius: 4px; font-weight: 700; font-size: 11px;"
        )

    def _stop_monitoring(self) -> None:
        self.engine.stop()
        self.btn_start.setText("START MONITOR")
        self.btn_start.setObjectName("PrimaryBtn")
        self.btn_start.style().unpolish(self.btn_start)
        self.btn_start.style().polish(self.btn_start)
        self.lbl_live_badge.setText("STANDBY")
        self.lbl_live_badge.setStyleSheet(
            "background-color: #1E293B; color: #94A3B8; padding: 3px 8px; "
            "border-radius: 4px; font-weight: 700; font-size: 11px;"
        )
        self._reset_flash_background()

    def _trigger_challenge(self, ctype: str) -> None:
        if not self.engine.is_running:
            QMessageBox.information(self, "Start Monitor First", "Click START MONITOR before running an Active Challenge.")
            return
        self.engine.start_challenge(ctype)

    def _toggle_recording(self, label: str) -> None:
        active, cur_label, _ = self.engine.recording_status
        if active:
            saved = self.engine.stop_dataset_recording()
            self.btn_rec_real.setText("Rec REAL")
            self.btn_rec_fake.setText("Rec FAKE")
            self._set_status_text(f"Recording stopped — saved {saved} aligned face crops ({cur_label}).")
            return
        if not self.engine.is_running:
            QMessageBox.information(self, "Start Monitor First", "Start monitoring before recording dataset crops.")
            return
        self.engine.start_dataset_recording(label=label)
        if label == "real":
            self.btn_rec_real.setText("STOP REC...")
        else:
            self.btn_rec_fake.setText("STOP REC...")

    def _on_export_report(self) -> None:
        out_dir = self.engine.export_report()
        card_png = out_dir / "forensic_report_card.png"
        if card_png.exists():
            try:
                os.startfile(str(card_png))
            except Exception:
                pass
        QMessageBox.information(
            self,
            "Forensic Report Exported",
            f"Saved Visual Report Card (PNG), JSON report, CSV timeline, and snapshot to:\n{out_dir}",
        )

    def _reset_flash_background(self) -> None:
        if self._last_flash_color is not None:
            self.preview_card.setStyleSheet("")
            self._last_flash_color = None

    def _render_analysis(self, res: FrameAnalysis) -> None:
        # 1. Annotate video frame with face bounding box, landmarks & pose HUD
        frame = res.frame_bgr.copy()
        col_qt = risk_color(res.risk_score, res.risk_level.value)
        col_bgr = (col_qt.blue(), col_qt.green(), col_qt.red())

        if res.face_box is not None:
            b = res.face_box
            cv2.rectangle(frame, (b.x1, b.y1), (b.x2, b.y2), col_bgr, 2)
            # Corner brackets for crisp SOC HUD look
            corner = max(12, min(28, b.width // 6))
            for (cx, cy, dx, dy) in (
                (b.x1, b.y1, 1, 1),
                (b.x2, b.y1, -1, 1),
                (b.x1, b.y2, 1, -1),
                (b.x2, b.y2, -1, -1),
            ):
                cv2.line(frame, (cx, cy), (cx + dx * corner, cy), col_bgr, 4)
                cv2.line(frame, (cx, cy), (cx, cy + dy * corner), col_bgr, 4)

            if b.landmarks_5 is not None:
                for pt in b.landmarks_5:
                    cv2.circle(frame, (int(pt[0]), int(pt[1])), 3, (255, 220, 80), -1)

            tag = f"{res.risk_level.value}"
            if res.risk_score is not None:
                tag += f" | {res.risk_score:.0f}/100"
            pose_tag = f"Yaw:{b.yaw:+.0f} Pitch:{b.pitch:+.0f}"

            cv2.rectangle(frame, (b.x1, max(0, b.y1 - 28)), (min(frame.shape[1], b.x1 + 310), b.y1), (15, 23, 42), -1)
            cv2.putText(frame, tag, (b.x1 + 6, max(18, b.y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col_bgr, 2)
            cv2.putText(
                frame,
                pose_tag,
                (b.x1, min(frame.shape[0] - 8, b.y2 + 18)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (203, 213, 225),
                1,
            )

        # If screen-illumination challenge is flashing, illuminate border strongly so screen casts real light!
        if res.challenge.active and res.challenge.screen_tint_bgr is not None:
            b_c, g_c, r_c = res.challenge.screen_tint_bgr
            self._last_flash_color = (b_c, g_c, r_c)
            self.preview_card.setStyleSheet(
                f"QFrame#Card {{ background-color: rgb({r_c},{g_c},{b_c}); border: 8px solid rgb({r_c},{g_c},{b_c}); border-radius: 10px; }}"
            )
            # Also draw bright border directly around preview for maximum facial reflection
            cv2.rectangle(frame, (0, 0), (frame.shape[1] - 1, frame.shape[0] - 1), (b_c, g_c, r_c), 34)
        else:
            self._reset_flash_background()

        # Recording badge on frame
        rec_active, rec_label, rec_count = self.engine.recording_status
        if rec_active:
            cv2.circle(frame, (24, 26), 8, (0, 0, 255), -1)
            cv2.putText(
                frame,
                f"REC {rec_label.upper()} ({rec_count})",
                (40, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 0, 255),
                2,
            )

        # Convert BGR -> QPixmap preserving aspect ratio
        rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        pix = QPixmap.fromImage(qimg).scaled(
            self.lbl_video.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.lbl_video.setPixmap(pix)

        # 2. Update Status & Big Score
        hex_col = col_qt.name()
        self.lbl_status_verdict.setText(res.risk_level.value)
        self.lbl_status_verdict.setStyleSheet(f"color: {hex_col}; font-size: 22px; font-weight: 800;")

        if res.risk_score is not None:
            self.lbl_big_score.setText(f"{res.risk_score:.0f} / 100")
            self.lbl_big_score.setStyleSheet(f"color: {hex_col}; font-size: 36px; font-weight: 900;")
        else:
            self.lbl_big_score.setText("-- / 100")
            self.lbl_big_score.setStyleSheet("color: #94A3B8; font-size: 36px; font-weight: 900;")

        self.lbl_conf.setText(f"Confidence: {res.confidence*100:.0f}%")

        if res.telemetry.virtual_camera_warning:
            self.lbl_vcam_notice.setText(f"[!] {res.telemetry.virtual_camera_warning}")
            self.lbl_vcam_notice.show()
        else:
            self.lbl_vcam_notice.hide()

        # 3. Module Bars
        self.bar_spatial.update_score(res.spatial.score, res.spatial.latency_ms)
        self.bar_temporal.update_score(res.temporal.score, res.temporal.latency_ms)
        self.bar_frequency.update_score(res.frequency.score, res.frequency.latency_ms)
        if res.scene is not None:
            self.bar_scene.update_score(res.scene.score, res.scene.latency_ms)
        else:
            self.bar_scene.update_score(None)
        self.bar_liveness.update_score(res.liveness.score, res.liveness.latency_ms)

        # 4. Challenge Banner
        if res.challenge.active:
            pct = int(res.challenge.progress * 100)
            self.lbl_challenge_banner.setText(f"ACTIVE CHALLENGE ({pct}%): {res.challenge.instruction}")
            self.lbl_challenge_banner.setStyleSheet(
                "background-color: #312E81; color: #E0E7FF; border: 1px solid #6366F1; "
                "border-radius: 6px; font-weight: 700; font-size: 12px;"
            )
        elif res.challenge.completed and res.challenge.summary:
            self.lbl_challenge_banner.setText(f"Last Challenge Result: {res.challenge.summary}")
            self.lbl_challenge_banner.setStyleSheet(
                "background-color: #0F172A; color: #38BDF8; border: 1px solid #1E293B; "
                "border-radius: 6px; font-weight: 600; font-size: 12px;"
            )

        # 5. Timeline Chart
        self.risk_chart.push(res.risk_score)

        # 6. Telemetry
        self.lbl_fps_val.setText(f"{res.telemetry.ai_fps:.1f}")
        self.lbl_lat_val.setText(f"{res.telemetry.total_latency_ms:.0f}")
        self.lbl_gpu_val.setText(f"{res.telemetry.gpu_util_pct:.0f}%")
        if res.telemetry.gpu_mem_total_mb > 0:
            self.lbl_vram_val.setText(
                f"{res.telemetry.gpu_mem_used_mb/1024:.1f}/{res.telemetry.gpu_mem_total_mb/1024:.0f}G"
            )
        else:
            self.lbl_vram_val.setText(f"CPU {res.telemetry.cpu_util_pct:.0f}%")

        # 7. Structured Key Indicators & Forensic Telemetry
        lines = []
        for sev, msg in build_structured_indicators(res):
            lines.append(f"[{sev}] {msg}")
        if res.spatial.metrics:
            m = res.spatial.metrics
            lines.append(
                f"  [Spatial] Head={m.get('p_fake_tight', 0):.0f}% | Portrait={m.get('p_fake_wide', 0):.0f}%"
            )
        if res.temporal.metrics:
            m = res.temporal.metrics
            lines.append(
                f"  [Temporal] Flicker={m.get('flicker_ratio', 0):.2f}x | "
                f"Slip={m.get('flow_slip', 0):.2f} | LAB Drift={m.get('color_drift', 0):.2f}"
            )
        if res.scene is not None and res.scene.metrics:
            m = res.scene.metrics
            cmos = "CMOS OK" if m.get("real_sensor_confirmed", 0) >= 0.5 else "Synthetic/Rigid BG"
            lines.append(
                f"  [Scene] BG-Std={m.get('bg_temp_std', 0):.2f} | Corr={m.get('bg_spatial_corr', 0):.2f} | {cmos}"
            )
        if res.frequency.metrics:
            m = res.frequency.metrics
            lines.append(
                f"  [Frequency] NoiseGap={m.get('noise_log_gap', 0):.2f} | "
                f"FFT-HF={m.get('fft_hf_ratio', 0):.2f} | Seam={m.get('seam_ratio', 0):.2f}x"
            )
        self.txt_findings.setPlainText("\n".join(lines))

    def closeEvent(self, event) -> None:
        self.engine.stop()
        event.accept()
