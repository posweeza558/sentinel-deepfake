"""Module 5: Scene Sensor Physics, Background Rigidity & Eye-Blink/Talking-Head Forensics.

Directly captures physical camera signatures that full-frame AI video generators
(Veo / Gemini / Sora / Kling / HeyGen) struggle to reproduce:
  1. Background Temporal Sensor Noise (CMOS shot/read noise std on static regions)
  2. Spatial Autocorrelation of Frame-to-Frame Background Diff
     (real CMOS sensor noise is spatially white/uncorrelated; diffusion drift is spatially blobby)
  3. Background Optical High-Pass Grain (synthetic bokeh/shelves lack camera grain)
  4. Eye-Blink Temporal Transition & Talking-Head Mouth-to-Background Rigidity Ratio
"""

from __future__ import annotations

from collections import deque
import time
from typing import Optional

import cv2
import numpy as np

from sentinel.types import FaceROI, ModuleScore


def _sigmoid_score(value: float, midpoint: float, steepness: float) -> float:
    z = np.clip((value - midpoint) * steepness, -20.0, 20.0)
    return float(100.0 / (1.0 + np.exp(-z)))


class ScenePhysicsDetector:
    """Fast (~3ms) camera sensor physics & blink/talking-head temporal analyzer."""

    def __init__(self, window_size: int = 36) -> None:
        self._prev_bg_gray: Optional[np.ndarray] = None
        self._prev_mouth: Optional[np.ndarray] = None
        self._prev_eyes: Optional[np.ndarray] = None

        self._bg_std_hist: deque[float] = deque(maxlen=window_size)
        self._bg_corr_hist: deque[float] = deque(maxlen=window_size)
        self._bg_hp_hist: deque[float] = deque(maxlen=window_size)
        self._mouth_motion_hist: deque[float] = deque(maxlen=window_size)
        self._eye_energy_hist: deque[float] = deque(maxlen=max(60, window_size * 2))
        self._eye_smooth_hist: deque[float] = deque(maxlen=window_size)

    def reset(self) -> None:
        self._prev_bg_gray = None
        self._prev_mouth = None
        self._prev_eyes = None
        self._bg_std_hist.clear()
        self._bg_corr_hist.clear()
        self._bg_hp_hist.clear()
        self._mouth_motion_hist.clear()
        self._eye_energy_hist.clear()
        self._eye_smooth_hist.clear()

    def analyze(self, frame_bgr: np.ndarray, roi: FaceROI) -> ModuleScore:
        t0 = time.perf_counter()

        # Resize frame to consistent 480p-width analysis scale for fast, resolution-normalized physics
        h, w = frame_bgr.shape[:2]
        scale = min(1.0, 640.0 / float(max(1, w)))
        small = cv2.resize(frame_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1.0 else frame_bgr
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
        sh, sw = gray.shape

        # Build background mask strictly outside the expanded person/face region
        b = roi.box
        fx1 = int(max(0, (b.x1 - b.width * 0.5) * scale))
        fx2 = int(min(sw, (b.x2 + b.width * 0.5) * scale))
        fy1 = int(max(0, (b.y1 - b.height * 0.35) * scale))
        fy2 = int(min(sh, (b.y2 + b.height * 1.4) * scale))

        bg_mask = np.ones((sh, sw), dtype=bool)
        bg_mask[fy1:fy2, fx1:fx2] = False
        # Also keep outer border margins if face fills center
        strip_w = max(16, int(sw * 0.16))

        # High-pass spatial background optical grain (camera noise vs AI synthetic smoothness)
        hp = gray - cv2.GaussianBlur(gray, (3, 3), 0)
        if np.sum(bg_mask) > 400:
            bg_hp_std = float(np.std(hp[bg_mask]))
        else:
            bg_hp_std = float(np.std(hp[:, :strip_w]))
        self._bg_hp_hist.append(bg_hp_std)

        # Temporal background sensor noise & spatial autocorrelation
        if self._prev_bg_gray is not None and self._prev_bg_gray.shape == gray.shape:
            diff = gray - self._prev_bg_gray
            static_bg = bg_mask & (np.abs(diff) < 12.0)
            if np.sum(static_bg) > 400:
                bg_temp_std = float(np.std(diff[static_bg]))
                self._bg_std_hist.append(bg_temp_std)

                # Measure lag-1 spatial autocorrelation on left/right static background strips
                left_d = diff[:, :strip_w]
                right_d = diff[:, sw - strip_w:]
                corrs = []
                for strip in (left_d, right_d):
                    a = strip[:, :-1].ravel()
                    b_arr = strip[:, 1:].ravel()
                    if np.std(a) > 1e-4 and np.std(b_arr) > 1e-4:
                        corrs.append(float(np.corrcoef(a, b_arr)[0, 1]))
                if corrs:
                    self._bg_corr_hist.append(float(np.mean(corrs)))

        self._prev_bg_gray = gray

        # Eye-region & Mouth-region temporal dynamics using YuNet 5-point landmarks
        mouth_motion = 0.0
        if b.landmarks_5 is not None and b.landmarks_5.shape == (5, 2):
            re, le, nose, rm, lm = b.landmarks_5
            # Eye band patch
            ex1 = int(max(0, min(re[0], le[0]) - b.width * 0.14))
            ex2 = int(min(w, max(re[0], le[0]) + b.width * 0.14))
            ey_mid = 0.5 * (re[1] + le[1])
            ey1 = int(max(0, ey_mid - b.height * 0.10))
            ey2 = int(min(h, ey_mid + b.height * 0.10))
            if (ex2 - ex1) >= 24 and (ey2 - ey1) >= 12:
                eye_patch = cv2.resize(
                    cv2.cvtColor(frame_bgr[ey1:ey2, ex1:ex2], cv2.COLOR_BGR2GRAY),
                    (64, 24),
                    interpolation=cv2.INTER_AREA,
                ).astype(np.float32)
                # Vertical edge energy drops sharply during natural eyelid closure
                gy = cv2.Sobel(eye_patch, cv2.CV_32F, 0, 1, ksize=3)
                eye_e = float(np.mean(np.abs(gy)))
                self._eye_energy_hist.append(eye_e)

                # Localized eye texture smoothing vs natural webcam grain
                eye_hp = eye_patch - cv2.GaussianBlur(eye_patch, (3, 3), 0)
                self._eye_smooth_hist.append(float(np.std(eye_hp)))
                self._prev_eyes = eye_patch

            # Mouth box patch
            mx1 = int(max(0, min(rm[0], lm[0]) - b.width * 0.12))
            mx2 = int(min(w, max(rm[0], lm[0]) + b.width * 0.12))
            my_mid = 0.5 * (rm[1] + lm[1])
            my1 = int(max(0, my_mid - b.height * 0.12))
            my2 = int(min(h, my_mid + b.height * 0.14))
            if (mx2 - mx1) >= 20 and (my2 - my1) >= 12:
                mouth_patch = cv2.resize(
                    cv2.cvtColor(frame_bgr[my1:my2, mx1:mx2], cv2.COLOR_BGR2GRAY),
                    (48, 32),
                    interpolation=cv2.INTER_AREA,
                ).astype(np.float32)
                if self._prev_mouth is not None:
                    mouth_motion = float(np.mean(np.abs(mouth_patch - self._prev_mouth)))
                    self._mouth_motion_hist.append(mouth_motion)
                self._prev_mouth = mouth_patch

        if len(self._bg_std_hist) < 5:
            return ModuleScore(
                name="Scene & Blink Physics",
                score=None,
                confidence=0.15,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                reasons=["Collecting background sensor & blink baseline..."],
            )

        mean_bg_std = float(np.mean(self._bg_std_hist))
        mean_bg_corr = float(np.mean(self._bg_corr_hist)) if self._bg_corr_hist else 0.25
        mean_bg_hp = float(np.mean(self._bg_hp_hist))
        mean_mouth = float(np.mean(self._mouth_motion_hist)) if self._mouth_motion_hist else 0.0

        # 1. Rigid / Frozen Low-Noise Background Score (Gemini Veo: std~0.7-0.9, hp~0.35-0.48)
        s_rigid = _sigmoid_score(1.25 - mean_bg_std, midpoint=0.18, steepness=5.5)
        # 2. Spatially Correlated Latent Background Drift (Gemini Veo: corr~0.56-0.68 vs CMOS ~0.0-0.30)
        s_corr = _sigmoid_score(mean_bg_corr, midpoint=0.44, steepness=9.5)
        # 3. Synthetic Background Smoothness (lack of camera optical grain)
        s_grain = _sigmoid_score(0.75 - mean_bg_hp, midpoint=0.18, steepness=7.5)

        # 4. Talking-head mouth motion over unnaturally frozen background
        mouth_bg_ratio = mean_mouth / (mean_bg_std + 0.35)
        s_talking_head = _sigmoid_score(mouth_bg_ratio, midpoint=4.2, steepness=1.1) if mean_mouth > 1.8 else 15.0

        # 5. Eye-blink transition regularity (check for blink absence or unnatural stability over long window)
        s_blink = 20.0
        blink_note = ""
        if len(self._eye_energy_hist) >= 35:
            arr = np.array(self._eye_energy_hist, dtype=np.float32)
            rel_cv = float(np.std(arr) / (np.mean(arr) + 1e-4))
            # Extremely flat eye energy (no blink transitions) OR unnatural micro-oscillation
            if rel_cv < 0.035:
                s_blink = 68.0
                blink_note = "Minimal natural eye-blink transition variation across analyzed sequence"
            elif rel_cv > 0.28:
                s_blink = 62.0
                blink_note = "Erratic eye-region edge transitions across consecutive frames"

        # Physical camera sensor authenticity flag (helps prevent false positives on real webcams!)
        # A real CMOS webcam shows either substantial uncorrelated temporal noise OR natural optical grain
        real_sensor_confirmed = (
            (mean_bg_std >= 1.25 and mean_bg_corr <= 0.42)
            or (mean_bg_hp >= 0.85 and mean_bg_corr <= 0.45)
        )

        total_score = float(np.clip(
            0.34 * s_rigid + 0.32 * s_corr + 0.18 * s_grain + 0.10 * s_talking_head + 0.06 * s_blink,
            0.0,
            100.0,
        ))

        reasons: list[str] = []
        if s_rigid >= 62 and s_corr >= 60:
            reasons.append(
                f"Unusually rigid background lacking natural camera sensor noise variation "
                f"(bg_std={mean_bg_std:.2f}, spatial_corr={mean_bg_corr:.2f})"
            )
        elif s_corr >= 68:
            reasons.append(
                f"Spatially correlated background temporal drift typical of neural video synthesis (corr={mean_bg_corr:.2f})"
            )
        if s_talking_head >= 65 and s_rigid >= 55:
            reasons.append(
                f"Synthetic talking-head motion profile: active speech movement against frozen background (ratio={mouth_bg_ratio:.1f}x)"
            )
        if blink_note:
            reasons.append(blink_note)

        latency_ms = (time.perf_counter() - t0) * 1000.0
        fill = min(1.0, len(self._bg_std_hist) / 16.0)

        return ModuleScore(
            name="Scene & Blink Physics",
            score=total_score,
            confidence=0.45 + 0.45 * fill,
            latency_ms=latency_ms,
            reasons=reasons,
            metrics={
                "bg_temp_std": mean_bg_std,
                "bg_spatial_corr": mean_bg_corr,
                "bg_hp_std": mean_bg_hp,
                "mouth_bg_ratio": mouth_bg_ratio,
                "real_sensor_confirmed": 1.0 if real_sensor_confirmed else 0.0,
            },
        )
