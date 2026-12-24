"""End-to-end verification tests for Sentinel Real-Time Deepfake Detection Pipeline."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import SentinelConfig
from sentinel.detectors.frequency import FrequencyDetector
from sentinel.detectors.liveness import ActiveChallengeEngine
from sentinel.detectors.spatial import SpatialDetector
from sentinel.detectors.temporal import TemporalDetector
from sentinel.fusion import TemporalScoreFusion
from sentinel.types import FaceBox, FaceROI, ModuleScore, RiskLevel


def _make_synthetic_roi(
    frame_idx: int,
    simulate_deeplivecam: bool = False,
    seed: int = 123,
) -> FaceROI:
    """Create deterministic synthetic face ROI comparing natural webcam vs DeepLiveCam artifacts."""
    rng = np.random.default_rng(seed + frame_idx)
    size = 224

    # Base textured skin/background with consistent webcam grain
    base = np.full((size, size, 3), (115, 135, 175), dtype=np.float32)
    yy, xx = np.mgrid[:size, :size]
    # Natural slow facial shading
    shading = 22.0 * np.cos((xx - 112) / 55.0) * np.cos((yy - 112) / 60.0)
    for c in range(3):
        base[:, :, c] += shading

    # Consistent camera noise across whole image
    cam_noise = rng.normal(0.0, 5.5, size=(size, size, 3)).astype(np.float32)
    img = np.clip(base + cam_noise, 0, 255).astype(np.uint8)

    # Inner elliptical face mask & surrounding outer ring
    inner = np.zeros((size, size), dtype=np.uint8)
    cv2.ellipse(inner, (112, 112), (46, 56), 0, 0, 360, 255, -1)
    mid = np.zeros((size, size), dtype=np.uint8)
    cv2.ellipse(mid, (112, 112), (55, 66), 0, 0, 360, 255, -1)
    outer_full = np.zeros((size, size), dtype=np.uint8)
    cv2.ellipse(outer_full, (112, 112), (76, 86), 0, 0, 360, 255, -1)
    outer = cv2.subtract(outer_full, mid)

    if simulate_deeplivecam:
        # Simulate core DeepLiveCam artifacts:
        # 1. 128x128 upscaled/smoothed inner face (breaks camera sensor noise continuity)
        swapped = cv2.GaussianBlur(img, (7, 7), 1.8)
        # 2. Per-frame Poisson blending color oscillation & subtle inner texture shimmer
        color_pump = np.array(
            [10.0 * np.sin(frame_idx * 1.1), -8.0 * np.cos(frame_idx * 0.9), 12.0 * np.sin(frame_idx * 1.3)],
            dtype=np.float32,
        )
        shimmer = rng.normal(0.0, 14.0, size=(size, size, 3)).astype(np.float32)
        swapped = np.clip(swapped.astype(np.float32) + color_pump + shimmer, 0, 255).astype(np.uint8)
        # 3. Slight 2px tracking lag shift inside swapped mask
        M = np.float32([[1, 0, 2.5 * np.sin(frame_idx)], [0, 1, 1.5 * np.cos(frame_idx)]])
        swapped = cv2.warpAffine(swapped, M, (size, size))

        # Blend swapped face into inner mask
        mask_f = cv2.GaussianBlur(inner.astype(np.float32) / 255.0, (5, 5), 0)[:, :, None]
        img = np.clip(swapped * mask_f + img * (1.0 - mask_f), 0, 255).astype(np.uint8)

    box = FaceBox(x1=60, y1=50, x2=220, y2=230, confidence=0.98)
    return FaceROI(
        box=box,
        tight_crop=img.copy(),
        wide_crop=img.copy(),
        inner_mask=inner,
        outer_ring_mask=outer,
        brightness=float(np.mean(img)),
        sharpness=85.0,
        quality_ok=True,
    )


def test_temporal_and_frequency_separation() -> None:
    cfg = SentinelConfig()

    # Real sequence
    t_real = TemporalDetector(cfg)
    f_real = FrequencyDetector(cfg)
    real_t_scores, real_f_scores = [], []
    for i in range(18):
        roi = _make_synthetic_roi(i, simulate_deeplivecam=False)
        tr = t_real.analyze(roi, spatial_score=15.0)
        fr = f_real.analyze(roi, run_analysis=True)
        if tr.score is not None:
            real_t_scores.append(tr.score)
        if fr.score is not None:
            real_f_scores.append(fr.score)

    # Simulated DeepLiveCam sequence
    t_fake = TemporalDetector(cfg)
    f_fake = FrequencyDetector(cfg)
    fake_t_scores, fake_f_scores = [], []
    for i in range(18):
        roi = _make_synthetic_roi(i, simulate_deeplivecam=True)
        tr = t_fake.analyze(roi, spatial_score=80.0 + (15.0 if i % 3 == 0 else 0.0))
        fr = f_fake.analyze(roi, run_analysis=True)
        if tr.score is not None:
            fake_t_scores.append(tr.score)
        if fr.score is not None:
            fake_f_scores.append(fr.score)

    real_t, fake_t = float(np.mean(real_t_scores)), float(np.mean(fake_t_scores))
    real_f, fake_f = float(np.mean(real_f_scores)), float(np.mean(fake_f_scores))
    print(f"[Test Temporal]  Real={real_t:.1f} vs DeepLiveCam-Sim={fake_t:.1f}")
    print(f"[Test Frequency] Real={real_f:.1f} vs DeepLiveCam-Sim={fake_f:.1f}")

    assert fake_t > real_t + 15.0, f"Temporal failed to separate real ({real_t}) vs fake ({fake_t})"
    assert fake_f > real_f + 15.0, f"Frequency failed to separate real ({real_f}) vs fake ({fake_f})"


def test_quality_gate_and_fusion() -> None:
    cfg = SentinelConfig()
    fusion = TemporalScoreFusion(cfg)

    low_q_roi = _make_synthetic_roi(0, simulate_deeplivecam=False)
    low_q_roi.quality_ok = False
    low_q_roi.quality_issues = ["Lighting too dark"]

    out = fusion.fuse(
        roi=low_q_roi,
        spatial=ModuleScore("Spatial AI", 90.0, 0.9),
        temporal=ModuleScore("Temporal Flow", 85.0, 0.9),
        frequency=ModuleScore("Frequency", 80.0, 0.8),
        liveness=ModuleScore("Active Liveness", None, 0.0),
    )
    print(f"[Test Quality Gate] Level={out.risk_level.value}, Reasons={out.reasons}")
    assert out.risk_level == RiskLevel.INSUFFICIENT_EVIDENCE


def test_active_illumination_challenge() -> None:
    # Verify photometric decoupling detection (outer reflects screen, swapped inner does not)
    eng = ActiveChallengeEngine()
    eng.start("illumination")
    eng._start_time = time.perf_counter()

    # Simulate timeline across phases
    for step in range(25):
        elapsed = step * 0.2
        eng._start_time = time.perf_counter() - elapsed
        roi = _make_synthetic_roi(step, simulate_deeplivecam=False)
        tint = eng.state.screen_tint_bgr or (120, 120, 120)
        # Outer skin reflects monitor tint cleanly; swapped inner stays static!
        outer = roi.outer_ring_mask > 127
        shift = np.array([(tint[0] - 120) * 0.25, (tint[1] - 120) * 0.25, (tint[2] - 120) * 0.25])
        arr = roi.tight_crop.astype(np.float32)
        arr[outer] = np.clip(arr[outer] + shift, 0, 255)
        roi.tight_crop = arr.astype(np.uint8)
        state, res = eng.update(roi, spatial_score=70.0, temporal_score=70.0)
        if state.completed:
            print(f"[Test Illumination Spoof] Risk={res.score:.1f} | {res.reasons[0]}")
            assert res.score is not None and res.score >= 65.0
            return
    raise AssertionError("Illumination challenge did not complete")


def test_spatial_neural_model() -> None:
    cfg = SentinelConfig()
    det = SpatialDetector(cfg)
    ok = det.load()
    print(f"[Test Spatial Neural] Loaded={ok} | Backend={det.backend_info}")
    assert ok, f"Spatial neural model failed to load: {det.backend_info}"

    roi = _make_synthetic_roi(0, simulate_deeplivecam=False)
    t0 = time.perf_counter()
    res = det.analyze(roi, run_inference=True)
    dt = (time.perf_counter() - t0) * 1000.0
    print(f"[Test Spatial Inference] Score={res.score:.1f} | Latency={dt:.1f}ms | Metrics={res.metrics}")
    assert res.score is not None and 0.0 <= res.score <= 100.0


if __name__ == "__main__":
    test_temporal_and_frequency_separation()
    test_quality_gate_and_fusion()
    test_active_illumination_challenge()
    test_spatial_neural_model()
    print("\nALL SENTINEL TESTS PASSED SUCCESSFULLY!")
