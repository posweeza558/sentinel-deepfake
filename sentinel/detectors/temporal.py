"""Module 2: Temporal Consistency & Flicker Detector.

Specifically targets frame-by-frame real-time Face Swap (DeepLiveCam / inswapper_128) flaws:
  1. Inner-face vs outer-head high-frequency texture flicker ratio
  2. Dense optical flow slip between inner swapped face and outer head contour
  3. Temporal instability in LAB color/luminance delta across the face-blending boundary
  4. Sudden 1-frame structural / neural-prediction micro-glitches (mask snapping/drop)
"""

from __future__ import annotations

from collections import deque
import time
from typing import Optional

import cv2
import numpy as np

from config import SentinelConfig
from sentinel.types import FaceROI, ModuleScore


def _sigmoid_score(value: float, midpoint: float, steepness: float) -> float:
    z = np.clip((value - midpoint) * steepness, -20.0, 20.0)
    return float(100.0 / (1.0 + np.exp(-z)))


class TemporalDetector:
    """Analyzes multi-frame temporal coherence over a 16-32 frame sliding window."""

    def __init__(self, config: SentinelConfig) -> None:
        self.config = config
        w = max(12, config.temporal_window_size)
        self._prev_gray_small: Optional[np.ndarray] = None
        self._prev_hp_inner: Optional[np.ndarray] = None
        self._prev_hp_outer: Optional[np.ndarray] = None
        self._prev_spatial: Optional[float] = None

        self._flicker_hist: deque[float] = deque(maxlen=w)
        self._slip_hist: deque[float] = deque(maxlen=w)
        self._lab_delta_hist: deque[np.ndarray] = deque(maxlen=w)
        self._glitch_hist: deque[float] = deque(maxlen=w)
        self._yaw_hist: deque[float] = deque(maxlen=w)
        self._frame_count: int = 0

    def reset(self) -> None:
        self._prev_gray_small = None
        self._prev_hp_inner = None
        self._prev_hp_outer = None
        self._prev_spatial = None
        self._flicker_hist.clear()
        self._slip_hist.clear()
        self._lab_delta_hist.clear()
        self._glitch_hist.clear()
        self._yaw_hist.clear()
        self._frame_count = 0

    def analyze(self, roi: FaceROI, spatial_score: Optional[float] = None) -> ModuleScore:
        t0 = time.perf_counter()
        self._frame_count += 1

        # Downscale aligned head crop (margin 0.55, matches inner/outer masks) to 112x112
        small_bgr = cv2.resize(roi.tight_crop, (112, 112), interpolation=cv2.INTER_AREA)
        small_gray = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY)
        small_inner = cv2.resize(roi.inner_mask, (112, 112), interpolation=cv2.INTER_NEAREST) > 127
        small_outer = cv2.resize(roi.outer_ring_mask, (112, 112), interpolation=cv2.INTER_NEAREST) > 127

        # High-pass texture map (isolates per-frame synthesis/enhancer shimmer)
        blur = cv2.GaussianBlur(small_gray.astype(np.float32), (5, 5), 0)
        hp = small_gray.astype(np.float32) - blur

        # LAB color delta between inner swapped region and outer real skin/neck ring
        lab = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        if np.any(small_inner) and np.any(small_outer):
            delta_lab = lab[small_inner].mean(axis=0) - lab[small_outer].mean(axis=0)
            self._lab_delta_hist.append(delta_lab)

        self._yaw_hist.append(roi.box.yaw)

        if self._prev_gray_small is None:
            self._prev_gray_small = small_gray
            self._prev_hp_inner = hp
            self._prev_hp_outer = hp
            self._prev_spatial = spatial_score
            return ModuleScore(
                name="Temporal Flow",
                score=None,
                confidence=0.0,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                reasons=["Warming up temporal window..."],
            )

        # 1. Inner vs Outer High-Frequency Texture Flicker Ratio
        hp_diff = np.abs(hp - self._prev_hp_inner)
        inner_flicker = float(hp_diff[small_inner].mean()) if np.any(small_inner) else 0.0
        outer_flicker = float(hp_diff[small_outer].mean()) if np.any(small_outer) else 0.0
        # Normalized ratio suppresses normal global camera noise or whole-head movement
        flicker_ratio = inner_flicker / (outer_flicker + 1.25)
        self._flicker_hist.append(flicker_ratio)

        # 2. Dense Optical Flow Slip (inner face motion vs outer head contour motion)
        flow = cv2.calcOpticalFlowFarneback(
            self._prev_gray_small,
            small_gray,
            None,
            pyr_scale=0.5,
            levels=2,
            winsize=11,
            iterations=2,
            poly_n=5,
            poly_sigma=1.1,
            flags=0,
        )
        if np.any(small_inner) and np.any(small_outer):
            v_in = np.median(flow[small_inner], axis=0)
            v_out = np.median(flow[small_outer], axis=0)
            # Inconsistency between inner face rigid vector and surrounding head contour
            slip_mag = float(np.linalg.norm(v_in - v_out))
            # Also check internal flow jitter relative to outer contour
            in_var = float(np.std(flow[small_inner]))
            out_var = float(np.std(flow[small_outer]))
            flow_incoherence = slip_mag / (float(np.linalg.norm(v_out)) + 1.0) + max(0.0, in_var - out_var) * 0.45
        else:
            flow_incoherence = 0.0
        self._slip_hist.append(flow_incoherence)

        # 3. Structural Micro-Glitch Detection (pure pixel-level, independent of Spatial AI jitter)
        # Sudden structural jump inside inner mask while outer stays stable -> face mask snap/drop
        inner_diff = np.abs(small_gray.astype(np.float32) - self._prev_gray_small.astype(np.float32))
        in_delta = float(inner_diff[small_inner].mean()) if np.any(small_inner) else 0.0
        out_delta = float(inner_diff[small_outer].mean()) if np.any(small_outer) else 0.0
        mask_snap = max(0.0, (in_delta - 1.45 * out_delta) / 14.0)
        self._glitch_hist.append(min(2.0, mask_snap))

        # Update previous frame cache
        self._prev_gray_small = small_gray
        self._prev_hp_inner = hp
        self._prev_spatial = spatial_score

        # Need at least 5 frames for meaningful temporal statistics
        if len(self._flicker_hist) < 5:
            return ModuleScore(
                name="Temporal Flow",
                score=None,
                confidence=0.2,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                reasons=["Collecting temporal baseline..."],
            )

        # Aggregate rolling window statistics
        mean_flicker = float(np.mean(self._flicker_hist))
        p90_flicker = float(np.percentile(self._flicker_hist, 90))
        mean_slip = float(np.mean(self._slip_hist))
        p90_slip = float(np.percentile(self._slip_hist, 90))
        max_glitch = float(np.max(self._glitch_hist))

        # Color/Luminance boundary drift across window (LAB standard deviation)
        if len(self._lab_delta_hist) >= 5:
            lab_mat = np.stack(self._lab_delta_hist, axis=0)
            # Chroma (A, B) drift is a strong indicator of Poisson-blending color pumping
            luma_std = float(np.std(lab_mat[:, 0]))
            chroma_std = float(np.mean(np.std(lab_mat[:, 1:], axis=0)))
            color_drift = 0.45 * luma_std + 1.15 * chroma_std
        else:
            color_drift = 0.0

        # Calibrated sub-scores (0..100)
        s_flicker = _sigmoid_score(0.6 * mean_flicker + 0.4 * p90_flicker, midpoint=1.42, steepness=3.8)
        s_slip = _sigmoid_score(0.5 * mean_slip + 0.5 * p90_slip, midpoint=1.15, steepness=2.6)
        s_color = _sigmoid_score(color_drift, midpoint=3.6, steepness=0.95)
        s_glitch = _sigmoid_score(max_glitch, midpoint=0.95, steepness=3.2)

        total_score = float(np.clip(
            0.34 * s_flicker + 0.26 * s_slip + 0.24 * s_color + 0.16 * s_glitch,
            0.0,
            100.0,
        ))

        reasons: list[str] = []
        if s_flicker >= 60:
            reasons.append(f"Inner-face texture shimmer detected (flicker ratio {mean_flicker:.2f}x)")
        if s_slip >= 60:
            reasons.append(f"Optical flow slip between face mask and head contour ({mean_slip:.2f})")
        if s_color >= 60:
            reasons.append(f"Unstable color/exposure blending across jawline (drift {color_drift:.2f})")
        if s_glitch >= 65:
            reasons.append("Micro-glitch / face-swap tracking snap observed between frames")

        # Confidence scales smoothly as window fills up
        window_fill = min(1.0, len(self._flicker_hist) / 16.0)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return ModuleScore(
            name="Temporal Flow",
            score=total_score,
            confidence=0.45 + 0.50 * window_fill,
            latency_ms=latency_ms,
            reasons=reasons,
            metrics={
                "flicker_ratio": mean_flicker,
                "flow_slip": mean_slip,
                "color_drift": color_drift,
                "glitch_peak": max_glitch,
                "s_flicker": s_flicker,
                "s_slip": s_slip,
                "s_color": s_color,
            },
        )
