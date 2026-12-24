"""Face detection (YuNet ONNX + Haar fallback), 5-point landmark tracking,
head-pose estimation, inner/outer mask extraction, and frame quality gating.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional
import urllib.request

import cv2
import numpy as np

from config import MODELS_DIR, SentinelConfig
from sentinel.types import FaceBox, FaceROI

YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
YUNET_PATH = MODELS_DIR / "face_detection_yunet_2023mar.onnx"


def ensure_yunet_model(download_if_missing: bool = True) -> Optional[Path]:
    """Ensure the lightweight (~230KB) OpenCV YuNet face detector ONNX file is present."""
    if YUNET_PATH.exists() and YUNET_PATH.stat().st_size > 10_000:
        return YUNET_PATH
    if not download_if_missing:
        return None
    try:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(YUNET_URL, str(YUNET_PATH))
        if YUNET_PATH.exists() and YUNET_PATH.stat().st_size > 10_000:
            return YUNET_PATH
    except Exception:
        pass
    return None


class FaceTracker:
    """Fast face detector + temporal box smoother + ROI/mask generator."""

    def __init__(self, config: SentinelConfig, allow_download: bool = True) -> None:
        self.config = config
        self._yunet: Optional[cv2.FaceDetectorYN] = None
        self._yunet_input_size: tuple[int, int] = (0, 0)
        self._haar = None
        if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
            try:
                self._haar = cv2.CascadeClassifier(
                    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
                )
            except Exception:
                self._haar = None
        self._prev_box: Optional[np.ndarray] = None
        self._prev_landmarks: Optional[np.ndarray] = None
        self._miss_count: int = 0

        yunet_file = ensure_yunet_model(download_if_missing=allow_download)
        if yunet_file is not None and hasattr(cv2, "FaceDetectorYN"):
            try:
                self._yunet = cv2.FaceDetectorYN.create(
                    str(yunet_file),
                    "",
                    (320, 320),
                    score_threshold=0.65,
                    nms_threshold=0.3,
                    top_k=5,
                )
            except Exception:
                self._yunet = None

    def reset(self) -> None:
        self._prev_box = None
        self._prev_landmarks = None
        self._miss_count = 0

    @property
    def backend_name(self) -> str:
        return "OpenCV YuNet (ONNX + 5pt Landmarks)" if self._yunet is not None else "OpenCV Haar Cascade"

    def detect_and_extract(self, frame_bgr: np.ndarray) -> Optional[FaceROI]:
        """Detect primary face, smooth tracking, estimate pose, and extract dual crops + masks."""
        h, w = frame_bgr.shape[:2]
        raw_box = self._detect_raw(frame_bgr)

        if raw_box is None:
            self._miss_count += 1
            if self._miss_count > 6:
                self._prev_box = None
                self._prev_landmarks = None
            return None

        self._miss_count = 0

        # Smooth bounding box to reduce detector jitter
        curr_vec = np.array([raw_box.x1, raw_box.y1, raw_box.x2, raw_box.y2], dtype=np.float32)
        if self._prev_box is not None:
            # Check IoU/distance so sudden face switches don't drag smoothly
            prev_w = max(1.0, self._prev_box[2] - self._prev_box[0])
            shift = np.linalg.norm(
                (curr_vec[:2] + curr_vec[2:]) * 0.5 - (self._prev_box[:2] + self._prev_box[2:]) * 0.5
            )
            alpha = 0.72 if shift < prev_w * 0.6 else 1.0
            smooth_vec = alpha * curr_vec + (1.0 - alpha) * self._prev_box
        else:
            smooth_vec = curr_vec
        self._prev_box = smooth_vec

        x1 = int(max(0, min(w - 1, round(smooth_vec[0]))))
        y1 = int(max(0, min(h - 1, round(smooth_vec[1]))))
        x2 = int(max(x1 + 1, min(w, round(smooth_vec[2]))))
        y2 = int(max(y1 + 1, min(h, round(smooth_vec[3]))))

        landmarks = raw_box.landmarks_5
        if landmarks is not None and self._prev_landmarks is not None:
            landmarks = 0.75 * landmarks + 0.25 * self._prev_landmarks
        self._prev_landmarks = landmarks

        yaw, pitch, roll = self._estimate_pose(landmarks, x1, y1, x2, y2)

        box = FaceBox(
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
            confidence=raw_box.confidence,
            landmarks_5=landmarks,
            yaw=yaw,
            pitch=pitch,
            roll=roll,
        )

        size = self.config.face_crop_size
        # Clamped zero-padding crops avoid mirror-border artifacts that fool Vision Transformers
        head_crop, head_rect = self._crop_square(frame_bgr, box, self.config.face_margin_tight, size)
        portrait_crop, _ = self._crop_square(frame_bgr, box, self.config.face_margin_wide, size)

        # Build inner/outer masks aligned to head_crop (margin ~0.55) for Temporal & Frequency forensics
        inner_mask, outer_ring_mask = self._build_forensic_masks(box, head_rect, size)

        # Quality assessment on head crop
        gray = cv2.cvtColor(head_crop, cv2.COLOR_BGR2GRAY)
        brightness = float(np.mean(gray))
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        issues: list[str] = []
        min_dim = min(box.width, box.height)
        if min_dim < self.config.min_face_size_px:
            issues.append(f"Face too small ({min_dim}px < {self.config.min_face_size_px}px)")
        if brightness < self.config.min_brightness:
            issues.append(f"Lighting too dark (luma {brightness:.0f})")
        elif brightness > self.config.max_brightness:
            issues.append(f"Overexposed face (luma {brightness:.0f})")
        if sharpness < self.config.min_sharpness_laplacian:
            issues.append(f"Severe blur (sharpness {sharpness:.1f})")

        return FaceROI(
            box=box,
            tight_crop=head_crop,
            wide_crop=portrait_crop,
            inner_mask=inner_mask,
            outer_ring_mask=outer_ring_mask,
            brightness=brightness,
            sharpness=sharpness,
            quality_ok=(len(issues) == 0),
            quality_issues=issues,
        )

    def _detect_raw(self, frame_bgr: np.ndarray) -> Optional[FaceBox]:
        h, w = frame_bgr.shape[:2]

        # Downscale large frames for ultra-fast detection (~4ms)
        max_side = 640
        scale = 1.0
        if max(h, w) > max_side:
            scale = max_side / float(max(h, w))
            det_img = cv2.resize(frame_bgr, (int(w * scale), int(h * scale)))
        else:
            det_img = frame_bgr

        dh, dw = det_img.shape[:2]

        if self._yunet is not None:
            if self._yunet_input_size != (dw, dh):
                self._yunet.setInputSize((dw, dh))
                self._yunet_input_size = (dw, dh)
            _, faces = self._yunet.detect(det_img)
            if faces is not None and len(faces) > 0:
                # Pick largest confident face
                best = max(faces, key=lambda f: float(f[2] * f[3]) * float(f[14]))
                inv = 1.0 / scale
                bx, by, bw, bh = best[0] * inv, best[1] * inv, best[2] * inv, best[3] * inv
                lm = np.array(
                    [
                        [best[4] * inv, best[5] * inv],    # right eye
                        [best[6] * inv, best[7] * inv],    # left eye
                        [best[8] * inv, best[9] * inv],    # nose
                        [best[10] * inv, best[11] * inv],  # right mouth
                        [best[12] * inv, best[13] * inv],  # left mouth
                    ],
                    dtype=np.float32,
                )
                return FaceBox(
                    x1=int(bx),
                    y1=int(by),
                    x2=int(bx + bw),
                    y2=int(by + bh),
                    confidence=float(best[14]),
                    landmarks_5=lm,
                )

        # Fallback to Haar Cascade (OpenCV 4.x only)
        if self._haar is None:
            return None
        gray = cv2.cvtColor(det_img, cv2.COLOR_BGR2GRAY)
        rects = self._haar.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(40, 40))
        if len(rects) == 0:
            return None
        bx, by, bw, bh = max(rects, key=lambda r: r[2] * r[3])
        inv = 1.0 / scale
        return FaceBox(
            x1=int(bx * inv),
            y1=int(by * inv),
            x2=int((bx + bw) * inv),
            y2=int((by + bh) * inv),
            confidence=0.80,
            landmarks_5=None,
        )

    @staticmethod
    def _estimate_pose(
        landmarks: Optional[np.ndarray],
        x1: int,
        y1: int,
        x2: int,
        y2: int,
    ) -> tuple[float, float, float]:
        """Fast geometric head pose (yaw, pitch, roll in degrees) from 5 facial landmarks."""
        if landmarks is None or landmarks.shape != (5, 2):
            return 0.0, 0.0, 0.0

        re, le, nose, rm, lm = landmarks
        eye_vec = le - re
        eye_dist = float(np.linalg.norm(eye_vec)) + 1e-6
        roll = float(math.degrees(math.atan2(eye_vec[1], eye_vec[0])))

        eye_mid = (re + le) * 0.5
        mouth_mid = (rm + lm) * 0.5

        # Horizontal nose offset relative to eye midpoint approximates yaw
        d_left = float(np.linalg.norm(nose - le))
        d_right = float(np.linalg.norm(nose - re))
        yaw_ratio = (d_right - d_left) / (d_right + d_left + 1e-6)
        yaw = float(np.clip(yaw_ratio * 95.0, -75.0, 75.0))

        # Vertical nose ratio between eye line and mouth line approximates pitch
        face_v = float(np.linalg.norm(mouth_mid - eye_mid)) + 1e-6
        nose_v = float(nose[1] - eye_mid[1]) / face_v
        pitch = float(np.clip((nose_v - 0.52) * 85.0, -60.0, 60.0))

        return yaw, pitch, roll

    @staticmethod
    def _crop_square(
        frame: np.ndarray,
        box: FaceBox,
        margin: float,
        out_size: int,
    ) -> tuple[np.ndarray, tuple[int, int, int, int]]:
        """Extract a clamped in-bounds square crop (no reflection padding artifacts)."""
        h, w = frame.shape[:2]
        cx, cy = box.center
        desired = int(round(max(box.width, box.height) * (1.0 + 2.0 * margin)))
        side = max(16, min(h, w, desired))

        x1 = int(round(cx - side * 0.5))
        y1 = int(round(cy - side * 0.5))
        x1 = max(0, min(w - side, x1))
        y1 = max(0, min(h - side, y1))
        x2 = x1 + side
        y2 = y1 + side

        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            crop = np.zeros((out_size, out_size, 3), dtype=np.uint8)
        else:
            interp = cv2.INTER_AREA if crop.shape[0] > out_size else cv2.INTER_CUBIC
            crop = cv2.resize(crop, (out_size, out_size), interpolation=interp)

        return crop, (x1, y1, x2, y2)

    @staticmethod
    def _build_forensic_masks(
        box: FaceBox,
        wide_rect: tuple[int, int, int, int],
        size: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build inner face mask (DeepLiveCam swapped oval) and surrounding outer ring mask."""
        wx1, wy1, wx2, wy2 = wide_rect
        ww = max(1.0, float(wx2 - wx1))
        wh = max(1.0, float(wy2 - wy1))

        cx = int(round(((box.x1 + box.x2) * 0.5 - wx1) / ww * size))
        cy = int(round(((box.y1 + box.y2) * 0.5 - wy1) / wh * size))
        ax = max(12, int(round((box.width * 0.42) / ww * size)))
        ay = max(14, int(round((box.height * 0.45) / wh * size)))

        inner = np.zeros((size, size), dtype=np.uint8)
        cv2.ellipse(inner, (cx, cy), (ax, ay), box.roll, 0, 360, 255, -1)

        mid = np.zeros((size, size), dtype=np.uint8)
        cv2.ellipse(mid, (cx, cy), (int(ax * 1.18), int(ay * 1.18)), box.roll, 0, 360, 255, -1)

        outer_full = np.zeros((size, size), dtype=np.uint8)
        cv2.ellipse(outer_full, (cx, cy), (int(ax * 1.65), int(ay * 1.60)), box.roll, 0, 360, 255, -1)

        outer_ring = cv2.subtract(outer_full, mid)
        return inner, outer_ring
