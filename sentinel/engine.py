"""Thread 2: Real-Time Sentinel Orchestration Engine.

Connects CaptureThread -> FaceTracker -> Spatial/Temporal/Frequency/Liveness Detectors
-> TemporalScoreFusion -> UI Callback + Telemetry + Evidence Export + Dataset Recorder.
"""

from __future__ import annotations

from collections import deque
import csv
from datetime import datetime
import json
from pathlib import Path
import subprocess
import threading
import time
from typing import Callable, Optional

import cv2
import numpy as np
import psutil

from config import DATA_DIR, REPORTS_DIR, SentinelConfig
from sentinel.capture import CaptureThread, LatestFrameBuffer
from sentinel.detectors.frequency import FrequencyDetector
from sentinel.detectors.liveness import ActiveChallengeEngine
from sentinel.detectors.scene_physics import ScenePhysicsDetector
from sentinel.detectors.spatial import SpatialDetector
from sentinel.detectors.temporal import TemporalDetector
from sentinel.face_tracker import FaceTracker
from sentinel.fusion import TemporalScoreFusion
from sentinel.report_card import generate_forensic_report_card
from sentinel.types import (
    ActiveChallengeState,
    FrameAnalysis,
    ModuleScore,
    RiskLevel,
    SourceType,
    Telemetry,
)


class HardwareMonitor(threading.Thread):
    """Low-overhead background sampler for CPU and NVIDIA GPU telemetry."""

    def __init__(self) -> None:
        super().__init__(daemon=True, name="Sentinel-HWMonitor")
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self.cpu_pct: float = 0.0
        self.gpu_pct: float = 0.0
        self.gpu_mem_used: float = 0.0
        self.gpu_mem_total: float = 0.0

    def stop(self) -> None:
        self._stop.set()

    def snapshot(self) -> tuple[float, float, float, float]:
        with self._lock:
            return self.cpu_pct, self.gpu_pct, self.gpu_mem_used, self.gpu_mem_total

    def run(self) -> None:
        while not self._stop.is_set():
            cpu = psutil.cpu_percent(interval=None)
            gpu, mem_u, mem_t = 0.0, 0.0, 0.0
            try:
                out = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=utilization.gpu,memory.used,memory.total",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                    timeout=1.5,
                    stderr=subprocess.DEVNULL,
                )
                first = out.strip().splitlines()[0]
                parts = [float(p.strip()) for p in first.split(",")]
                if len(parts) == 3:
                    gpu, mem_u, mem_t = parts
            except Exception:
                pass
            with self._lock:
                self.cpu_pct = cpu
                self.gpu_pct = gpu
                self.gpu_mem_used = mem_u
                self.gpu_mem_total = mem_t
            self._stop.wait(1.2)


class SentinelEngine:
    """Real-time multi-threaded Deepfake Detection Pipeline."""

    def __init__(
        self,
        config: Optional[SentinelConfig] = None,
        on_result: Optional[Callable[[FrameAnalysis], None]] = None,
        on_status: Optional[Callable[[str], None]] = None,
        allow_download: bool = True,
    ) -> None:
        self.config = config or SentinelConfig()
        self.on_result = on_result
        self.on_status = on_status

        self.buffer = LatestFrameBuffer()
        self.tracker = FaceTracker(self.config, allow_download=allow_download)
        self.spatial = SpatialDetector(self.config)
        self.temporal = TemporalDetector(self.config)
        self.frequency = FrequencyDetector(self.config)
        self.scene_physics = ScenePhysicsDetector()
        self.liveness = ActiveChallengeEngine()
        self.fusion = TemporalScoreFusion(self.config)

        self._capture_thread: Optional[CaptureThread] = None
        self._infer_thread: Optional[threading.Thread] = None
        self._hw_monitor: Optional[HardwareMonitor] = None
        self._stop_event = threading.Event()
        self._running = False

        self._virtual_cam_warning: Optional[str] = None
        self._history: deque[dict] = deque(maxlen=600)
        self._latest_analysis: Optional[FrameAnalysis] = None
        self._history_lock = threading.Lock()

        # Built-in Dataset Recorder state (for Phase 4 DeepLiveCam fine-tuning)
        self._rec_lock = threading.Lock()
        self._rec_active = False
        self._rec_label = "real"
        self._rec_dir: Optional[Path] = None
        self._rec_count = 0

    @property
    def is_running(self) -> bool:
        return self._running

    def _emit_status(self, msg: str) -> None:
        if self.on_status:
            self.on_status(msg)

    def load_models(self, model_id: Optional[str] = None, force_hf: bool = False) -> bool:
        self._emit_status(f"Loading spatial neural model ({model_id or self.config.spatial_model_id})...")
        ok = self.spatial.load(model_id=model_id, force_hf=force_hf)
        if ok:
            self._emit_status(f"Model ready: {self.spatial.backend_info}")
        else:
            self._emit_status(f"Spatial model warning: {self.spatial.backend_info}")
        return ok

    def start(
        self,
        source_type: SourceType = SourceType.WEBCAM,
        camera_index: int = 0,
        video_path: Optional[str] = None,
        screen_region: Optional[dict[str, int]] = None,
        virtual_cam_warning: Optional[str] = None,
    ) -> None:
        if self._running:
            self.stop()

        self._stop_event.clear()
        self.buffer.reset()
        self.reset_detectors()
        self._virtual_cam_warning = virtual_cam_warning

        self._capture_thread = CaptureThread(
            buffer=self.buffer,
            source_type=source_type,
            camera_index=camera_index,
            video_path=video_path,
            screen_region=screen_region,
            width=self.config.camera_width,
            height=self.config.camera_height,
            target_fps=self.config.camera_fps_target,
        )
        self._capture_thread.start()

        self._hw_monitor = HardwareMonitor()
        self._hw_monitor.start()

        self._infer_thread = threading.Thread(
            target=self._inference_loop,
            daemon=True,
            name="Sentinel-InferenceThread",
        )
        self._running = True
        self._infer_thread.start()
        self._emit_status(f"Monitoring active ({source_type.value})")

    def stop(self) -> None:
        self._stop_event.set()
        self.stop_dataset_recording()
        if self._capture_thread is not None:
            self._capture_thread.stop()
            self._capture_thread.join(timeout=2.0)
            self._capture_thread = None
        if self._infer_thread is not None:
            self._infer_thread.join(timeout=2.5)
            self._infer_thread = None
        if self._hw_monitor is not None:
            self._hw_monitor.stop()
            self._hw_monitor = None
        self._running = False
        self._emit_status("Monitoring stopped")

    def reset_detectors(self) -> None:
        self.tracker.reset()
        self.spatial.reset()
        self.temporal.reset()
        self.frequency.reset()
        self.scene_physics.reset()
        self.liveness.reset()
        self.fusion.reset()

    def start_challenge(self, challenge_type: str) -> None:
        self.liveness.start(challenge_type)

    def cancel_challenge(self) -> None:
        self.liveness.cancel()

    def start_dataset_recording(self, label: str, subject_tag: str = "subject1") -> Path:
        """Start saving aligned tight+wide face crops for Phase 4 DeepLiveCam fine-tuning."""
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = DATA_DIR / "custom_live" / label / f"{subject_tag}_{ts}"
        out_dir.mkdir(parents=True, exist_ok=True)
        with self._rec_lock:
            self._rec_label = label
            self._rec_dir = out_dir
            self._rec_count = 0
            self._rec_active = True
        self._emit_status(f"Recording [{label}] dataset samples to {out_dir}")
        return out_dir

    def stop_dataset_recording(self) -> int:
        with self._rec_lock:
            was_active = self._rec_active
            count = self._rec_count
            self._rec_active = False
        if was_active:
            self._emit_status(f"Saved {count} face crops for training.")
        return count

    @property
    def recording_status(self) -> tuple[bool, str, int]:
        with self._rec_lock:
            return self._rec_active, self._rec_label, self._rec_count

    def process_single_frame(
        self,
        frame_bgr: np.ndarray,
        frame_id: int,
        timestamp: float,
        processed_idx: int,
    ) -> FrameAnalysis:
        """Run full multi-module forensic pipeline on one frame (also used by batch evaluator)."""
        t_start = time.perf_counter()
        roi = self.tracker.detect_and_extract(frame_bgr)

        if roi is None:
            challenge_state, liveness_res = self.liveness.update(None, None, None)
            empty_mod = lambda n: ModuleScore(name=n, score=None, confidence=0.0)
            fusion_out = self.fusion.fuse(
                None,
                empty_mod("Spatial AI"),
                empty_mod("Temporal Flow"),
                empty_mod("Frequency"),
                liveness_res,
                virtual_cam_warning=self._virtual_cam_warning,
            )
            total_ms = (time.perf_counter() - t_start) * 1000.0
            tel = self._build_telemetry(total_ms, 0.0, 0.0, 0.0, 0.0)
            return FrameAnalysis(
                timestamp=timestamp,
                frame_id=frame_id,
                frame_bgr=frame_bgr,
                face_box=None,
                risk_score=None,
                raw_risk_score=None,
                risk_level=fusion_out.risk_level,
                confidence=0.0,
                spatial=empty_mod("Spatial AI"),
                temporal=empty_mod("Temporal Flow"),
                frequency=empty_mod("Frequency"),
                liveness=liveness_res,
                challenge=challenge_state,
                reasons=fusion_out.reasons,
                telemetry=tel,
            )

        # Save face crop if dataset recording is active (every 2nd frame for diversity)
        with self._rec_lock:
            if self._rec_active and self._rec_dir is not None and (processed_idx % 2 == 0):
                self._rec_count += 1
                cv2.imwrite(str(self._rec_dir / f"tight_{self._rec_count:05d}.jpg"), roi.tight_crop)
                cv2.imwrite(str(self._rec_dir / f"wide_{self._rec_count:05d}.jpg"), roi.wide_crop)

        # Staggered scheduling for high real-time FPS
        run_spatial = (processed_idx % max(1, self.config.spatial_interval_frames)) == 0
        run_freq = (processed_idx % max(1, self.config.frequency_interval_frames)) == 0

        spatial_res = self.spatial.analyze(roi, run_inference=run_spatial)
        temporal_res = self.temporal.analyze(roi, spatial_score=spatial_res.score)
        freq_res = self.frequency.analyze(roi, run_analysis=run_freq)
        scene_res = self.scene_physics.analyze(frame_bgr, roi)
        challenge_state, liveness_res = self.liveness.update(roi, spatial_res.score, temporal_res.score)

        fusion_out = self.fusion.fuse(
            roi=roi,
            spatial=spatial_res,
            temporal=temporal_res,
            frequency=freq_res,
            liveness=liveness_res,
            scene=scene_res,
            virtual_cam_warning=self._virtual_cam_warning,
        )

        total_ms = (time.perf_counter() - t_start) * 1000.0
        tel = self._build_telemetry(
            total_ms=total_ms,
            spatial_ms=spatial_res.latency_ms,
            temporal_ms=temporal_res.latency_ms,
            freq_ms=freq_res.latency_ms,
            ai_fps=0.0,
        )

        return FrameAnalysis(
            timestamp=timestamp,
            frame_id=frame_id,
            frame_bgr=frame_bgr,
            face_box=roi.box,
            risk_score=fusion_out.smoothed_score,
            raw_risk_score=fusion_out.raw_score,
            risk_level=fusion_out.risk_level,
            confidence=fusion_out.confidence,
            spatial=spatial_res,
            temporal=temporal_res,
            frequency=freq_res,
            liveness=liveness_res,
            scene=scene_res,
            challenge=challenge_state,
            reasons=fusion_out.reasons,
            telemetry=tel,
        )

    def _build_telemetry(
        self,
        total_ms: float,
        spatial_ms: float,
        temporal_ms: float,
        freq_ms: float,
        ai_fps: float,
    ) -> Telemetry:
        cpu, gpu, mem_u, mem_t = (0.0, 0.0, 0.0, 0.0)
        if self._hw_monitor is not None:
            cpu, gpu, mem_u, mem_t = self._hw_monitor.snapshot()
        cap_fps = self._capture_thread.capture_fps if self._capture_thread is not None else 0.0
        return Telemetry(
            capture_fps=cap_fps,
            ai_fps=ai_fps,
            total_latency_ms=total_ms,
            spatial_ms=spatial_ms,
            temporal_ms=temporal_ms,
            frequency_ms=freq_ms,
            gpu_util_pct=gpu,
            gpu_mem_used_mb=mem_u,
            gpu_mem_total_mb=mem_t,
            cpu_util_pct=cpu,
            device_name=self.spatial.device_label,
            dropped_frames=self.buffer.dropped_frames,
            virtual_camera_warning=self._virtual_cam_warning,
        )

    def _inference_loop(self) -> None:
        processed_idx = 0
        ai_times: list[float] = []

        while not self._stop_event.is_set():
            if self._capture_thread and self._capture_thread.error:
                self._emit_status(f"Capture error: {self._capture_thread.error}")
                time.sleep(0.25)
                continue

            frame, frame_id, ts = self.buffer.get_latest()
            if frame is None:
                time.sleep(0.005)
                continue

            analysis = self.process_single_frame(frame, frame_id, ts, processed_idx)
            processed_idx += 1

            now = time.perf_counter()
            ai_times.append(now)
            while len(ai_times) > 1 and (now - ai_times[0]) > 1.0:
                ai_times.pop(0)
            ai_fps = (
                (len(ai_times) - 1) / max(1e-6, ai_times[-1] - ai_times[0])
                if len(ai_times) >= 2
                else 0.0
            )
            analysis.telemetry.ai_fps = ai_fps

            with self._history_lock:
                self._latest_analysis = analysis
                self._history.append(
                    {
                        "timestamp": datetime.now().isoformat(timespec="milliseconds"),
                        "frame_id": frame_id,
                        "risk_level": analysis.risk_level.value,
                        "risk_score": round(analysis.risk_score, 2) if analysis.risk_score is not None else None,
                        "spatial": round(analysis.spatial.score, 2) if analysis.spatial.score is not None else None,
                        "temporal": round(analysis.temporal.score, 2) if analysis.temporal.score is not None else None,
                        "frequency": round(analysis.frequency.score, 2) if analysis.frequency.score is not None else None,
                        "liveness": round(analysis.liveness.score, 2) if analysis.liveness.score is not None else None,
                        "latency_ms": round(analysis.telemetry.total_latency_ms, 1),
                        "ai_fps": round(ai_fps, 1),
                        "reasons": analysis.reasons,
                    }
                )

            if self.on_result is not None:
                self.on_result(analysis)

    def export_report(self) -> Path:
        """Export session forensic log (JSON + CSV) and latest annotated snapshot."""
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = REPORTS_DIR / f"sentinel_report_{ts}"
        out_dir.mkdir(parents=True, exist_ok=True)

        with self._history_lock:
            rows = list(self._history)
            latest = self._latest_analysis

        # Write JSON summary
        scores = [r["risk_score"] for r in rows if r["risk_score"] is not None]
        summary = {
            "generated_at": datetime.now().isoformat(),
            "spatial_backend": self.spatial.backend_info,
            "face_tracker": self.tracker.backend_name,
            "frames_logged": len(rows),
            "mean_risk_score": round(float(np.mean(scores)), 2) if scores else None,
            "max_risk_score": round(float(np.max(scores)), 2) if scores else None,
            "virtual_camera_warning": self._virtual_cam_warning,
            "timeline": rows,
        }
        (out_dir / "forensic_report.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        # Write CSV timeline
        if rows:
            with (out_dir / "timeline.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=[
                        "timestamp", "frame_id", "risk_level", "risk_score",
                        "spatial", "temporal", "frequency", "liveness",
                        "latency_ms", "ai_fps",
                    ],
                )
                writer.writeheader()
                for r in rows:
                    writer.writerow({k: r.get(k) for k in writer.fieldnames})

        # Save snapshot + Executive Visual Forensic Report Card (DeepFakeCheck-style PNG)
        if latest is not None:
            cv2.imwrite(str(out_dir / "latest_snapshot.jpg"), latest.frame_bgr)
            try:
                mean_s = float(np.mean(scores)) if scores else latest.risk_score
                generate_forensic_report_card(
                    latest,
                    out_dir / "forensic_report_card.png",
                    mean_risk_score=mean_s,
                )
            except Exception:
                pass

        self._emit_status(f"Forensic report exported to {out_dir}")
        return out_dir
