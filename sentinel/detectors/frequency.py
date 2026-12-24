"""Module 3: Frequency Domain & DeepLiveCam Upscaling Forensics Detector.

Camera-invariant forensic comparisons between the inner face oval (swapped region in
DeepLiveCam / inswapper_128 + GFPGAN) and the surrounding real head/skin ring:
  1. Camera sensor noise-floor discontinuity (SRM High-Pass residual inner vs outer)
  2. Sharpness discontinuity (Laplacian energy inner vs outer: catches 128x128 blur OR GFPGAN halo)
  3. 2D FFT azimuthal radial high-frequency ratio mismatch (inner vs outer)
  4. 8x8 Block DCT high-frequency ratio mismatch (inner blocks vs outer ring blocks)
  5. Elliptical mask-seam chromatic gradient anomaly
"""

from __future__ import annotations

import time
from typing import Optional

import cv2
import numpy as np

from config import SentinelConfig
from sentinel.types import FaceROI, ModuleScore


def _sigmoid_score(value: float, midpoint: float, steepness: float) -> float:
    z = np.clip((value - midpoint) * steepness, -20.0, 20.0)
    return float(100.0 / (1.0 + np.exp(-z)))


class FrequencyDetector:
    """Camera-invariant FFT / DCT / Noise-Floor forensic analyzer tailored to real-time face swapping."""

    def __init__(self, config: SentinelConfig) -> None:
        self.config = config
        self._last_result: Optional[ModuleScore] = None

        # Precompute 2D Hanning window & radial rings for 128x128 FFT
        n = 128
        han1d = np.hanning(n).astype(np.float32)
        self._han2d = np.outer(han1d, han1d)
        yy, xx = np.ogrid[:n, :n]
        cy, cx = n // 2, n // 2
        radius = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
        self._radial_bins = np.clip((radius / (n * 0.5) * 31.0).astype(np.int32), 0, 31)

        # SRM-inspired 3x3 high-pass sensor noise residual kernel
        self._srm_kernel = np.array(
            [[-1.0, 2.0, -1.0],
             [2.0, -4.0, 2.0],
             [-1.0, 2.0, -1.0]],
            dtype=np.float32,
        ) / 4.0

    def reset(self) -> None:
        self._last_result = None

    def _fft_hf_ratio(self, patch_128: np.ndarray) -> float:
        centered = (patch_128 - float(np.mean(patch_128))) * self._han2d
        fft_mag = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(centered))))
        mid_mask = (self._radial_bins >= 4) & (self._radial_bins <= 14)
        high_mask = (self._radial_bins >= 18) & (self._radial_bins <= 30)
        mid_e = float(np.mean(fft_mag[mid_mask])) + 1e-5
        high_e = float(np.mean(fft_mag[high_mask]))
        return high_e / mid_e

    @staticmethod
    def _masked_dct_hf_ratio(gray_224: np.ndarray, mask_224: np.ndarray) -> float:
        """Compute average 8x8 DCT high-frequency ratio specifically on blocks inside `mask_224`."""
        hf_ratios = []
        for y in range(0, 224 - 8, 12):
            for x in range(0, 224 - 8, 12):
                m_blk = mask_224[y:y + 8, x:x + 8]
                if np.mean(m_blk) < 180.0:
                    continue
                blk = gray_224[y:y + 8, x:x + 8]
                d = np.abs(cv2.dct(blk))
                total = float(np.sum(d[1:, :]) + np.sum(d[0, 1:])) + 1e-5
                hf = float(np.sum(d[4:, 4:]))
                hf_ratios.append(hf / total)
        return float(np.mean(hf_ratios)) if hf_ratios else 0.0

    def analyze(self, roi: FaceROI, run_analysis: bool = True) -> ModuleScore:
        if not run_analysis and self._last_result is not None:
            return self._last_result

        t0 = time.perf_counter()
        wide = roi.tight_crop  # margin 0.55 head crop aligned 1:1 with inner_mask & outer_ring_mask
        gray = cv2.cvtColor(wide, cv2.COLOR_BGR2GRAY).astype(np.float32)
        inner = roi.inner_mask > 127
        outer = roi.outer_ring_mask > 127

        if not np.any(inner) or not np.any(outer):
            return ModuleScore(name="Frequency", score=None, confidence=0.0)

        # 1. Camera Sensor Noise-Floor Discontinuity (SRM High-Pass Residual)
        noise_res = cv2.filter2D(gray, cv2.CV_32F, self._srm_kernel)
        inner_noise = float(np.std(noise_res[inner]))
        outer_noise = float(np.std(noise_res[outer]))
        noise_log_gap = abs(float(np.log((inner_noise + 0.5) / (outer_noise + 0.5))))

        # 2. Inner-vs-Outer Sharpness Discontinuity (Laplacian energy)
        lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
        inner_sharp = float(np.mean(np.abs(lap[inner])))
        outer_sharp = float(np.mean(np.abs(lap[outer])))
        sharp_log_gap = abs(float(np.log((inner_sharp + 0.8) / (outer_sharp + 0.8))))

        # 3. Camera-Invariant 2D FFT + 8x8 DCT High-Frequency Mismatch (Inner vs Outer)
        # Extract centered 128x128 inner region vs outer background border strips
        inner_patch = gray[48:176, 48:176]
        fft_inner = self._fft_hf_ratio(inner_patch)
        # Build 128x128 mosaic from the four outer border bands of wide_crop (outside face oval)
        top_strip = gray[:32, :128]
        bot_strip = gray[-32:, -128:]
        left_strip = gray[:128, :32].T
        right_strip = gray[-128:, -32:].T
        outer_mosaic = np.vstack([top_strip, bot_strip, left_strip, right_strip])
        fft_outer = self._fft_hf_ratio(outer_mosaic)
        fft_gap = abs(fft_inner - fft_outer)

        dct_inner = self._masked_dct_hf_ratio(gray, roi.inner_mask)
        dct_outer = self._masked_dct_hf_ratio(gray, roi.outer_ring_mask)
        dct_gap = abs(dct_inner - dct_outer)
        spectral_mismatch = fft_gap * 1.4 + dct_gap * 2.5

        # 4. Mask Boundary Seam Chroma & Luminance Step Anomaly
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        dilated = cv2.dilate(roi.inner_mask, kernel)
        eroded = cv2.erode(roi.inner_mask, kernel)
        seam_band = cv2.subtract(dilated, eroded) > 127

        lab = cv2.cvtColor(wide, cv2.COLOR_BGR2LAB).astype(np.float32)
        gx_a = cv2.Sobel(lab[:, :, 1], cv2.CV_32F, 1, 0, ksize=3)
        gy_a = cv2.Sobel(lab[:, :, 1], cv2.CV_32F, 0, 1, ksize=3)
        gx_b = cv2.Sobel(lab[:, :, 2], cv2.CV_32F, 1, 0, ksize=3)
        gy_b = cv2.Sobel(lab[:, :, 2], cv2.CV_32F, 0, 1, ksize=3)
        chroma_grad = np.sqrt(gx_a**2 + gy_a**2 + gx_b**2 + gy_b**2)

        seam_grad = float(np.mean(chroma_grad[seam_band])) if np.any(seam_band) else 0.0
        ref_grad = float(min(
            np.mean(chroma_grad[eroded > 127]) if np.any(eroded > 127) else 1.0,
            np.mean(chroma_grad[outer]) if np.any(outer) else 1.0,
        ))
        seam_ratio = seam_grad / (ref_grad + 1.2)

        # Calibrated sub-scores (0..100): real webcams with textured backgrounds naturally reach
        # noise_log_gap ~0.35; upscaled inswapper_128 / GFPGAN mismatches push >0.48
        s_noise = _sigmoid_score(noise_log_gap, midpoint=0.46, steepness=6.0)
        s_sharp = _sigmoid_score(sharp_log_gap, midpoint=0.48, steepness=5.5)
        s_spec = _sigmoid_score(spectral_mismatch, midpoint=0.25, steepness=10.0)
        s_seam = _sigmoid_score(seam_ratio, midpoint=1.70, steepness=3.2)

        total_score = float(np.clip(
            0.35 * s_noise + 0.27 * s_sharp + 0.23 * s_spec + 0.15 * s_seam,
            0.0,
            100.0,
        ))

        reasons: list[str] = []
        if s_noise >= 60:
            direction = "smoother/denoised" if inner_noise < outer_noise else "noisier/sharpened"
            reasons.append(f"Sensor noise-floor mismatch: inner face is {direction} than surrounding head")
        if s_sharp >= 60:
            direction = "softer (upscaled)" if inner_sharp < outer_sharp else "over-sharpened (enhancer)"
            reasons.append(f"Sharpness discontinuity across face boundary ({direction})")
        if s_spec >= 62:
            reasons.append(f"Inner-vs-outer FFT/DCT spectral mismatch (FFT gap {fft_gap:.2f}, DCT gap {dct_gap:.2f})")
        if s_seam >= 65:
            reasons.append(f"Chromatic gradient seam along elliptical face contour ({seam_ratio:.2f}x)")

        latency_ms = (time.perf_counter() - t0) * 1000.0
        result = ModuleScore(
            name="Frequency",
            score=total_score,
            confidence=0.80,
            latency_ms=latency_ms,
            reasons=reasons,
            metrics={
                "noise_log_gap": noise_log_gap,
                "sharp_log_gap": sharp_log_gap,
                "fft_hf_ratio": fft_inner,
                "fft_gap": fft_gap,
                "dct_gap": dct_gap,
                "seam_ratio": seam_ratio,
            },
        )
        self._last_result = result
        return result
