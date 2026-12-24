"""Thread 1: Multi-source video capture (Webcam / Virtual Camera / Screen / Video File)
with Latest-Frame Queue and advisory Windows Virtual Camera detection.
"""

from __future__ import annotations

import platform
import subprocess
import threading
import time
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from sentinel.types import SourceType

try:
    import mss
except ImportError:
    mss = None


@dataclass
class CameraInfo:
    index: int
    name: str
    is_virtual: bool = False


def list_camera_devices(
    virtual_keywords: tuple[str, ...],
    max_probe: int = 5,
) -> list[CameraInfo]:
    """Discover available cameras on Windows and flag known virtual cameras (advisory)."""
    friendly_names: list[str] = []

    if platform.system() == "Windows":
        try:
            cmd = [
                "powershell",
                "-NoProfile",
                "-Command",
                (
                    "Get-PnpDevice -Class Camera,Image -Status OK -ErrorAction SilentlyContinue "
                    "| Select-Object -ExpandProperty FriendlyName"
                ),
            ]
            out = subprocess.check_output(cmd, text=True, timeout=3, stderr=subprocess.DEVNULL)
            friendly_names = [line.strip() for line in out.splitlines() if line.strip()]
        except Exception:
            friendly_names = []

    cameras: list[CameraInfo] = []
    for idx in range(max_probe):
        cap = None
        try:
            backend = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY
            cap = cv2.VideoCapture(idx, backend)
            if cap is not None and cap.isOpened():
                name = friendly_names[idx] if idx < len(friendly_names) else f"Camera {idx}"
                low = name.lower()
                is_virt = any(kw in low for kw in virtual_keywords)
                cameras.append(CameraInfo(index=idx, name=name, is_virtual=is_virt))
        except Exception:
            pass
        finally:
            if cap is not None:
                cap.release()

    # Fallback entry so UI always allows trying index 0
    if not cameras:
        cameras.append(CameraInfo(index=0, name="Default Camera (0)", is_virtual=False))
    return cameras


class LatestFrameBuffer:
    """Thread-safe 1-slot buffer that always keeps the newest frame (prevents lag buildup)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._frame: Optional[np.ndarray] = None
        self._frame_id: int = 0
        self._timestamp: float = 0.0
        self._dropped: int = 0
        self._consumed_id: int = 0

    def put(self, frame: np.ndarray, timestamp: float) -> None:
        with self._lock:
            if self._frame is not None and self._frame_id > self._consumed_id:
                self._dropped += 1
            self._frame_id += 1
            self._frame = frame
            self._timestamp = timestamp

    def get_latest(self) -> tuple[Optional[np.ndarray], int, float]:
        with self._lock:
            if self._frame is None or self._frame_id == self._consumed_id:
                return None, self._frame_id, self._timestamp
            self._consumed_id = self._frame_id
            return self._frame.copy(), self._frame_id, self._timestamp

    @property
    def dropped_frames(self) -> int:
        with self._lock:
            return self._dropped

    def reset(self) -> None:
        with self._lock:
            self._frame = None
            self._frame_id = 0
            self._consumed_id = 0
            self._dropped = 0


class CaptureThread(threading.Thread):
    """Dedicated capture thread supporting Webcam, Virtual Camera, Screen Region, and Video File."""

    def __init__(
        self,
        buffer: LatestFrameBuffer,
        source_type: SourceType = SourceType.WEBCAM,
        camera_index: int = 0,
        video_path: Optional[str] = None,
        screen_region: Optional[dict[str, int]] = None,
        width: int = 1280,
        height: int = 720,
        target_fps: int = 30,
        loop_video: bool = True,
    ) -> None:
        super().__init__(daemon=True, name="Sentinel-CaptureThread")
        self.buffer = buffer
        self.source_type = source_type
        self.camera_index = camera_index
        self.video_path = video_path
        self.screen_region = screen_region
        self.width = width
        self.height = height
        self.target_fps = max(1, target_fps)
        self.loop_video = loop_video

        self._stop_event = threading.Event()
        self._fps_lock = threading.Lock()
        self._capture_fps: float = 0.0
        self._error: Optional[str] = None

    @property
    def capture_fps(self) -> float:
        with self._fps_lock:
            return self._capture_fps

    @property
    def error(self) -> Optional[str]:
        return self._error

    def stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        if self.source_type == SourceType.SCREEN:
            self._run_screen()
        elif self.source_type == SourceType.VIDEO_FILE:
            self._run_video_file()
        else:
            self._run_webcam()

    def _update_fps(self, frame_times: list[float], now: float) -> None:
        frame_times.append(now)
        while len(frame_times) > 1 and (now - frame_times[0]) > 1.0:
            frame_times.pop(0)
        if len(frame_times) >= 2:
            span = frame_times[-1] - frame_times[0]
            if span > 1e-6:
                with self._fps_lock:
                    self._capture_fps = (len(frame_times) - 1) / span

    def _run_webcam(self) -> None:
        backend = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY
        cap = cv2.VideoCapture(self.camera_index, backend)
        if not cap.isOpened():
            cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            self._error = f"Cannot open camera index {self.camera_index}"
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.target_fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        frame_times: list[float] = []
        try:
            while not self._stop_event.is_set():
                ok, frame = cap.read()
                if not ok or frame is None:
                    time.sleep(0.01)
                    continue
                now = time.perf_counter()
                self.buffer.put(frame, now)
                self._update_fps(frame_times, now)
        finally:
            cap.release()

    def _run_video_file(self) -> None:
        if not self.video_path:
            self._error = "No video path specified"
            return
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            self._error = f"Cannot open video file: {self.video_path}"
            return

        src_fps = cap.get(cv2.CAP_PROP_FPS)
        if not src_fps or src_fps <= 1 or src_fps > 120:
            src_fps = float(self.target_fps)
        frame_interval = 1.0 / src_fps
        frame_times: list[float] = []

        try:
            while not self._stop_event.is_set():
                t0 = time.perf_counter()
                ok, frame = cap.read()
                if not ok or frame is None:
                    if self.loop_video:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    break
                now = time.perf_counter()
                self.buffer.put(frame, now)
                self._update_fps(frame_times, now)
                elapsed = time.perf_counter() - t0
                sleep_time = frame_interval - elapsed
                if sleep_time > 0.001:
                    time.sleep(sleep_time)
        finally:
            cap.release()

    def _run_screen(self) -> None:
        if mss is None:
            self._error = "mss package is not installed; cannot capture screen."
            return
        frame_interval = 1.0 / float(self.target_fps)
        frame_times: list[float] = []

        with mss.mss() as sct:
            monitor = self.screen_region or sct.monitors[1]
            while not self._stop_event.is_set():
                t0 = time.perf_counter()
                try:
                    raw = sct.grab(monitor)
                    frame = np.asarray(raw, dtype=np.uint8)[:, :, :3]  # BGRA -> BGR
                    frame = np.ascontiguousarray(frame)
                except Exception as exc:
                    self._error = f"Screen capture error: {exc}"
                    time.sleep(0.05)
                    continue
                now = time.perf_counter()
                self.buffer.put(frame, now)
                self._update_fps(frame_times, now)
                elapsed = time.perf_counter() - t0
                sleep_time = frame_interval - elapsed
                if sleep_time > 0.001:
                    time.sleep(sleep_time)
