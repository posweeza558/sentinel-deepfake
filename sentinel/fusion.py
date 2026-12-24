"""Temporal Score Fusion, Multi-Modal Agreement, and Uncertainty / Quality Gate."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np

from config import SentinelConfig
from sentinel.types import FaceROI, ModuleScore, RiskLevel


@dataclass
class FusionOutput:
    smoothed_score: Optional[float]
    raw_score: Optional[float]
    risk_level: RiskLevel
    confidence: float
    reasons: list[str]


class TemporalScoreFusion:
    """Combines Spatial, Temporal, Frequency, and Active Liveness scores over time."""

    def __init__(self, config: SentinelConfig) -> None:
        self.config = config
        self._ema_score: Optional[float] = None
        self._window: deque[float] = deque(maxlen=max(12, config.temporal_window_size))
        self._valid_frames: int = 0

    def reset(self) -> None:
        self._ema_score = None
        self._window.clear()
        self._valid_frames = 0

    def fuse(
        self,
        roi: Optional[FaceROI],
        spatial: ModuleScore,
        temporal: ModuleScore,
        frequency: ModuleScore,
        liveness: ModuleScore,
        scene: Optional[ModuleScore] = None,
        virtual_cam_warning: Optional[str] = None,
    ) -> FusionOutput:
        if roi is None:
            return FusionOutput(
                smoothed_score=None,
                raw_score=None,
                risk_level=RiskLevel.NO_FACE,
                confidence=0.0,
                reasons=["No face detected in frame"],
            )

        # Quality Gate: refuse to make false claims on dark/tiny/heavily blurred faces
        if not roi.quality_ok:
            return FusionOutput(
                smoothed_score=self._ema_score,
                raw_score=None,
                risk_level=RiskLevel.INSUFFICIENT_EVIDENCE,
                confidence=0.15,
                reasons=[f"Low image quality: {'; '.join(roi.quality_issues)}"],
            )

        self._valid_frames += 1

        has_liveness = liveness.score is not None and liveness.confidence >= 0.50
        if has_liveness:
            weight_map = [
                (spatial, self.config.weight_spatial_active),
                (temporal, self.config.weight_temporal_active),
                (frequency, self.config.weight_frequency_active),
                (liveness, self.config.weight_liveness_active),
            ]
        else:
            weight_map = [
                (spatial, self.config.weight_spatial),
                (temporal, self.config.weight_temporal),
                (frequency, self.config.weight_frequency),
            ]

        weighted_sum = 0.0
        total_weight = 0.0
        conf_sum = 0.0
        active_modules = 0
        high_risk_votes = 0

        for mod, base_w in weight_map:
            if mod.score is None or mod.confidence <= 0.05:
                continue
            eff_w = base_w * mod.confidence
            weighted_sum += mod.score * eff_w
            total_weight += eff_w
            conf_sum += mod.confidence
            active_modules += 1
            if mod.score >= 65.0:
                high_risk_votes += 1

        if total_weight <= 1e-6 or active_modules == 0:
            return FusionOutput(
                smoothed_score=None,
                raw_score=None,
                risk_level=RiskLevel.INSUFFICIENT_EVIDENCE,
                confidence=0.0,
                reasons=["Waiting for forensic detectors to initialize..."],
            )

        swap_score = weighted_sum / total_weight

        # Cross-modal Face-Swap corroboration:
        # If close-up Head spatial flagged >=70% AND Temporal/Frequency/Liveness also detect
        # physical face-swap artifacts (>=45), restore full close-up weight (catches DeepLiveCam
        # inside a real room where Portrait view sees real background).
        p_head = float(spatial.metrics.get("p_fake_tight", spatial.score or 0.0)) if spatial.metrics else (spatial.score or 0.0)
        p_port = float(spatial.metrics.get("p_fake_wide", spatial.score or 0.0)) if spatial.metrics else (spatial.score or 0.0)
        phys_corroborated = (
            (temporal.score is not None and temporal.score >= 45.0)
            or (frequency.score is not None and frequency.score >= 48.0)
            or (has_liveness and liveness.score is not None and liveness.score >= 60.0)
        )
        if p_head >= 70.0 and phys_corroborated:
            aux_score = max(
                temporal.score if temporal.score is not None else 0.0,
                frequency.score if frequency.score is not None else 0.0,
                liveness.score if (has_liveness and liveness.score is not None) else 0.0,
            )
            swap_score = max(swap_score, 0.55 * p_head + 0.45 * aux_score)

        # Multi-modal consensus boost for Face-Swap (when >=2 independent modules flag manipulation)
        if high_risk_votes >= 2:
            swap_score = min(100.0, swap_score + 6.5 * (high_risk_votes - 1))

        # Dual-Path Threat Fusion with Physical Camera Sensor Verification:
        # Path A (swap_score): Face-swap / DeepLiveCam (inner face swapped onto real head/background).
        # Path B (synth_score): Full-frame AI video generation (Veo / Sora / Kling / HeyGen), where
        #   BOTH Spatial AI (head + portrait) AND Scene Physics (rigid low-noise/correlated background,
        #   lack of authentic CMOS sensor noise) agree!
        # False-Positive Guard: If physical CMOS sensor noise is confirmed on a live camera AND
        #   Temporal + Frequency see NO face-swap artifacts, block uncorroborated single-model AI alarms.
        scene_score = scene.score if (scene is not None and scene.score is not None) else None
        real_sensor_ok = bool(scene is not None and scene.metrics.get("real_sensor_confirmed", 0.0) >= 0.5)

        synth_score = 0.0
        reasons: list[str] = []
        if spatial.score is not None and spatial.score >= 70.0 and p_head >= 55.0 and p_port >= 70.0:
            if scene_score is not None and scene_score >= 52.0:
                # Corroborated Full-Frame AI Video (Spatial + Rigid/Synthetic Background Physics agree!)
                synth_score = 0.65 * spatial.score + 0.35 * scene_score
            elif scene_score is None:
                # Scene physics still warming up (e.g. static single image) -> moderate synthesis estimate
                aux_max = max(
                    temporal.score if temporal.score is not None else 0.0,
                    frequency.score if frequency.score is not None else 0.0,
                )
                synth_score = 0.85 * spatial.score + 0.15 * aux_max
            elif not real_sensor_ok and scene_score >= 38.0:
                synth_score = 0.60 * spatial.score + 0.40 * scene_score
            else:
                # Physical CMOS camera sensor verified in background + no Temporal/Frequency swap signs ->
                # suppress domain-shift false positive on real laptop webcams!
                synth_score = 0.0

            if synth_score > 0.0 and has_liveness and liveness.score is not None and liveness.score <= 25.0 and liveness.confidence >= 0.75:
                synth_score = 0.60 * synth_score + 0.40 * liveness.score

        # If ALL 3 physical forensic modules (Temporal, Frequency, Scene CMOS Physics) confirm authentic
        # physical camera capture, attenuate an uncorroborated Spatial-only domain-shift spike
        if (
            real_sensor_ok
            and not phys_corroborated
            and (temporal.score is not None and temporal.score < 32.0)
            and (frequency.score is not None and frequency.score < 35.0)
            and (scene_score is not None and scene_score < 38.0)
        ):
            swap_score = min(
                swap_score,
                0.20 * (spatial.score or 0.0) + 0.30 * temporal.score + 0.28 * frequency.score + 0.22 * scene_score,
            )
            reasons.append("Physical camera sensor & temporal continuity verified (suppressing spatial domain drift)")

        raw_score = max(swap_score, synth_score)

        if synth_score >= self.config.threshold_manipulated and synth_score > swap_score + 8.0:
            reasons.append("Threat Type: Full-frame AI video synthesis (Veo/Sora/Avatar signature)")
        elif swap_score >= self.config.threshold_manipulated:
            reasons.append("Threat Type: Partial face manipulation / Real-time Face Swap signature")

        # Small advisory boost if input comes from a known virtual camera driver
        if virtual_cam_warning:
            raw_score = min(100.0, raw_score + self.config.virtual_cam_advisory_boost)
            reasons.append(f"Advisory: {virtual_cam_warning}")

        raw_score = float(np.clip(raw_score, 0.0, 100.0))
        self._window.append(raw_score)

        # Exponential moving average blended with rolling window median for glitch immunity
        if self._ema_score is None:
            self._ema_score = raw_score
        else:
            alpha = self.config.ema_alpha
            self._ema_score = alpha * raw_score + (1.0 - alpha) * self._ema_score

        window_med = float(np.median(self._window))
        smoothed = float(np.clip(0.65 * self._ema_score + 0.35 * window_med, 0.0, 100.0))

        # Collect human-readable explanations from contributing modules
        modules_list = (spatial, temporal, frequency, liveness) + ((scene,) if scene is not None else ())
        for mod in modules_list:
            for r in mod.reasons:
                if r not in reasons and not r.startswith("Idle") and not r.startswith("Warming") and not r.startswith("Collecting"):
                    reasons.append(r)

        avg_conf = conf_sum / active_modules
        warmup_factor = min(1.0, self._valid_frames / float(max(1, self.config.min_frames_for_verdict)))
        overall_conf = float(np.clip(avg_conf * warmup_factor, 0.0, 1.0))

        # Require minimum warm-up frames and sufficient confidence before strong verdicts
        if self._valid_frames < self.config.min_frames_for_verdict or overall_conf < 0.35:
            level = RiskLevel.INSUFFICIENT_EVIDENCE
            if not reasons:
                reasons.append(
                    f"Collecting multi-frame evidence ({self._valid_frames}/{self.config.min_frames_for_verdict} frames)..."
                )
        elif smoothed >= self.config.threshold_manipulated:
            level = RiskLevel.LIKELY_MANIPULATED
        elif smoothed >= self.config.threshold_suspicious:
            level = RiskLevel.SUSPICIOUS
        else:
            level = RiskLevel.LIKELY_AUTHENTIC
            if not reasons:
                reasons.append("No significant spatial, temporal, or spectral anomalies detected")

        return FusionOutput(
            smoothed_score=smoothed,
            raw_score=raw_score,
            risk_level=level,
            confidence=overall_conf,
            reasons=reasons[:6],
        )
