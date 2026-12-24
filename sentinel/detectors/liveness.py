"""Module 4: Active Challenge & Stress-Test Liveness Engine.

Unlike naive blink checks (which DeepLiveCam easily passes), this module implements
3 active forensic challenges designed specifically to break real-time face swappers:
  1. Illumination Reflection Test (Active Photometric Challenge):
     Flashes structured color tints on the PC monitor and verifies inner-face vs outer-skin
     chromatic reflection correlation.
  2. Profile Head-Turn Stress Test:
     Requires left/right yaw turns (>25 deg) while measuring spatial/temporal artifact spikes
     at steep head angles where DeepLiveCam tracking clips or degrades.
  3. Hand-Occlusion Stress Test:
     Asks subject to pass hand over cheek; detects mask clipping / spatial instability.
"""

from __future__ import annotations

import time
from typing import Optional

import cv2
import numpy as np

from sentinel.types import ActiveChallengeState, FaceROI, ModuleScore


class ActiveChallengeEngine:
    """Interactive state machine running on-demand active liveness stress tests."""

    # Illumination sequence: (duration_sec, BGR screen tint, label)
    _ILLUM_PHASES = [
        (0.7, (120, 120, 120), "Keep face centered — calibrating baseline lighting..."),
        (1.1, (255, 220, 40),  "Hold still — flashing CYAN light reflection..."),
        (1.1, (220, 40, 255),  "Hold still — flashing MAGENTA light reflection..."),
        (1.1, (40, 190, 255),  "Hold still — flashing AMBER light reflection..."),
        (0.5, (120, 120, 120), "Finalizing photometric reflection analysis..."),
    ]

    def __init__(self) -> None:
        self._state = ActiveChallengeState()
        self._start_time: float = 0.0

        # Illumination buffers
        self._illum_emitted_rb: list[float] = []
        self._illum_inner_rb: list[float] = []
        self._illum_outer_rb: list[float] = []

        # Head-turn buffers
        self._turned_left: bool = False
        self._turned_right: bool = False
        self._turn_spatial_peak: float = 0.0
        self._turn_temporal_peak: float = 0.0
        self._turn_baseline_spatial: list[float] = []

        # Occlusion buffers
        self._occ_baseline_spatial: list[float] = []
        self._occ_stress_spatial: list[float] = []
        self._occ_stress_temporal: list[float] = []
        self._occ_color_change: list[float] = []
        self._occ_baseline_rgb: Optional[np.ndarray] = None

        self._last_completed_score: Optional[ModuleScore] = None

    @property
    def state(self) -> ActiveChallengeState:
        return self._state

    @property
    def last_result(self) -> ModuleScore:
        if self._last_completed_score is not None:
            return self._last_completed_score
        return ModuleScore(
            name="Active Liveness",
            score=None,
            confidence=0.0,
            reasons=["Idle — run an Active Challenge for extra verification"],
        )

    def reset(self) -> None:
        self._state = ActiveChallengeState()
        self._last_completed_score = None
        self._clear_buffers()

    def _clear_buffers(self) -> None:
        self._illum_emitted_rb.clear()
        self._illum_inner_rb.clear()
        self._illum_outer_rb.clear()
        self._turned_left = False
        self._turned_right = False
        self._turn_spatial_peak = 0.0
        self._turn_temporal_peak = 0.0
        self._turn_baseline_spatial.clear()
        self._occ_baseline_spatial.clear()
        self._occ_stress_spatial.clear()
        self._occ_stress_temporal.clear()
        self._occ_color_change.clear()
        self._occ_baseline_rgb = None

    def start(self, challenge_type: str) -> None:
        """Start one of: 'illumination', 'head_turn', 'occlusion'."""
        self._clear_buffers()
        self._start_time = time.perf_counter()
        self._state = ActiveChallengeState(
            active=True,
            challenge_type=challenge_type,
            instruction="Preparing active challenge...",
            progress=0.0,
            completed=False,
        )

    def cancel(self) -> None:
        self._state = ActiveChallengeState()

    def update(
        self,
        roi: Optional[FaceROI],
        spatial_score: Optional[float],
        temporal_score: Optional[float],
    ) -> tuple[ActiveChallengeState, ModuleScore]:
        if not self._state.active:
            return self._state, self.last_result

        elapsed = time.perf_counter() - self._start_time
        ctype = self._state.challenge_type

        if ctype == "illumination":
            self._update_illumination(elapsed, roi)
        elif ctype == "head_turn":
            self._update_head_turn(elapsed, roi, spatial_score, temporal_score)
        elif ctype == "occlusion":
            self._update_occlusion(elapsed, roi, spatial_score, temporal_score)

        return self._state, self.last_result

    def _update_illumination(self, elapsed: float, roi: Optional[FaceROI]) -> None:
        total_dur = sum(p[0] for p in self._ILLUM_PHASES)
        self._state.progress = float(np.clip(elapsed / total_dur, 0.0, 1.0))

        # Find current flash phase
        acc = 0.0
        tint = (120, 120, 120)
        instr = ""
        for dur, bgr, msg in self._ILLUM_PHASES:
            if elapsed < acc + dur:
                tint = bgr
                instr = msg
                break
            acc += dur

        self._state.screen_tint_bgr = tint
        self._state.instruction = instr

        if roi is not None:
            inner = roi.inner_mask > 127
            outer = roi.outer_ring_mask > 127
            if np.any(inner) and np.any(outer):
                in_bgr = roi.tight_crop[inner].mean(axis=0)
                out_bgr = roi.tight_crop[outer].mean(axis=0)
                # Track R-B chromatic shift (cyan = negative R-B, amber/magenta = positive R-B)
                self._illum_emitted_rb.append(float(tint[2] - tint[0]))
                self._illum_inner_rb.append(float(in_bgr[2] - in_bgr[0]))
                self._illum_outer_rb.append(float(out_bgr[2] - out_bgr[0]))

        if elapsed >= total_dur:
            self._finalize_illumination()

    def _finalize_illumination(self) -> None:
        self._state.active = False
        self._state.screen_tint_bgr = None
        self._state.completed = True

        if len(self._illum_emitted_rb) < 12:
            self._state.summary = "Insufficient frames captured during illumination test."
            self._last_completed_score = ModuleScore(
                name="Active Liveness",
                score=None,
                confidence=0.0,
                reasons=[self._state.summary],
            )
            return

        emit = np.array(self._illum_emitted_rb, dtype=np.float32)
        inn = np.array(self._illum_inner_rb, dtype=np.float32)
        out = np.array(self._illum_outer_rb, dtype=np.float32)

        def safe_corr(a: np.ndarray, b: np.ndarray) -> float:
            if np.std(a) < 1e-4 or np.std(b) < 1e-4:
                return 0.0
            return float(np.corrcoef(a, b)[0, 1])

        corr_inner = safe_corr(emit, inn)
        corr_outer = safe_corr(emit, out)
        corr_sync = safe_corr(inn, out)

        # Natural reflection shows positive correlation with screen color AND inner/outer sync.
        # In bright rooms ambient light may wash out both equally, so outer reflection acts as control!
        reasons: list[str] = []
        if corr_outer > 0.30 and (corr_outer - corr_inner) > 0.25:
            # Strongest photometric spoof signature: outer skin/background reflects monitor,
            # but swapped inner face suppresses/ignores the screen light!
            risk = float(np.clip(75.0 + (corr_outer - corr_inner) * 40.0, 70.0, 96.0))
            reasons.append(
                f"Photometric decoupling: outer skin reflected screen tint (r={corr_outer:.2f}) "
                f"but inner face did not (r={corr_inner:.2f})"
            )
            conf = 0.90
        elif corr_inner >= 0.35 and corr_sync >= 0.35:
            risk = float(np.clip(22.0 - corr_inner * 18.0, 5.0, 28.0))
            reasons.append(f"Natural screen-light reflection verified on face (r={corr_inner:.2f})")
            conf = 0.85
        elif corr_outer < 0.15 and corr_inner < 0.15:
            # Room is too bright for monitor light to register cleanly -> avoid false alarm
            risk = 40.0
            reasons.append("Ambient lighting too bright for decisive screen reflection (neutral)")
            conf = 0.35
        else:
            risk = float(np.clip(58.0 - corr_inner * 30.0, 30.0, 80.0))
            reasons.append(f"Weak/inconsistent facial light reflection (inner r={corr_inner:.2f})")
            conf = 0.65

        self._state.risk_score = risk
        self._state.summary = reasons[0]
        self._last_completed_score = ModuleScore(
            name="Active Liveness",
            score=risk,
            confidence=conf,
            reasons=reasons,
            metrics={
                "corr_inner": corr_inner,
                "corr_outer": corr_outer,
                "corr_sync": corr_sync,
            },
        )

    def _update_head_turn(
        self,
        elapsed: float,
        roi: Optional[FaceROI],
        spatial_score: Optional[float],
        temporal_score: Optional[float],
    ) -> None:
        max_dur = 7.0
        self._state.progress = float(np.clip(elapsed / max_dur, 0.0, 1.0))

        if roi is not None:
            yaw = roi.box.yaw
            if abs(yaw) < 10.0 and spatial_score is not None:
                self._turn_baseline_spatial.append(spatial_score)

            if yaw <= -22.0:
                self._turned_left = True
            if yaw >= 22.0:
                self._turned_right = True

            # Record stress artifacts during steep head angles (>18 deg)
            if abs(yaw) >= 18.0:
                if spatial_score is not None:
                    self._turn_spatial_peak = max(self._turn_spatial_peak, spatial_score)
                if temporal_score is not None:
                    self._turn_temporal_peak = max(self._turn_temporal_peak, temporal_score)

        if not self._turned_left:
            self._state.instruction = "Turn head LEFT (>25 deg) slowly..."
        elif not self._turned_right:
            self._state.instruction = "Left OK! Now turn head RIGHT (>25 deg)..."
        else:
            self._finalize_head_turn(completed_both=True)
            return

        if elapsed >= max_dur:
            self._finalize_head_turn(completed_both=(self._turned_left and self._turned_right))

    def _finalize_head_turn(self, completed_both: bool) -> None:
        self._state.active = False
        self._state.completed = True

        base_s = float(np.mean(self._turn_baseline_spatial)) if self._turn_baseline_spatial else 25.0
        spike = max(0.0, self._turn_spatial_peak - base_s)

        reasons: list[str] = []
        if not completed_both:
            risk = 68.0
            reasons.append("Head-turn challenge incomplete within time limit")
            conf = 0.60
        elif spike >= 22.0 or self._turn_temporal_peak >= 68.0:
            risk = float(np.clip(55.0 + spike * 0.9 + max(0.0, self._turn_temporal_peak - 50.0) * 0.5, 65.0, 95.0))
            reasons.append(
                f"Manipulation artifacts spiked during profile turn "
                f"(spatial +{spike:.0f}, temporal peak {self._turn_temporal_peak:.0f})"
            )
            conf = 0.85
        else:
            risk = float(np.clip(18.0 + spike * 0.4, 8.0, 35.0))
            reasons.append("Profile head-turn completed with stable facial geometry")
            conf = 0.80

        self._state.risk_score = risk
        self._state.summary = reasons[0]
        self._last_completed_score = ModuleScore(
            name="Active Liveness",
            score=risk,
            confidence=conf,
            reasons=reasons,
            metrics={
                "completed_both": 1.0 if completed_both else 0.0,
                "profile_spatial_spike": spike,
                "profile_temporal_peak": self._turn_temporal_peak,
            },
        )

    def _update_occlusion(
        self,
        elapsed: float,
        roi: Optional[FaceROI],
        spatial_score: Optional[float],
        temporal_score: Optional[float],
    ) -> None:
        total_dur = 5.5
        self._state.progress = float(np.clip(elapsed / total_dur, 0.0, 1.0))

        if elapsed < 1.5:
            self._state.instruction = "Keep face clear (baseline)..."
            if roi is not None:
                if spatial_score is not None:
                    self._occ_baseline_spatial.append(spatial_score)
                inner = roi.inner_mask > 127
                if np.any(inner):
                    rgb = roi.tight_crop[inner].mean(axis=0)
                    self._occ_baseline_rgb = rgb if self._occ_baseline_rgb is None else 0.8 * self._occ_baseline_rgb + 0.2 * rgb
        elif elapsed < 4.2:
            self._state.instruction = "Place your HAND over one cheek for 2 seconds!"
            if roi is not None:
                if spatial_score is not None:
                    self._occ_stress_spatial.append(spatial_score)
                if temporal_score is not None:
                    self._occ_stress_temporal.append(temporal_score)
                inner = roi.inner_mask > 127
                if np.any(inner) and self._occ_baseline_rgb is not None:
                    diff = float(np.linalg.norm(roi.tight_crop[inner].mean(axis=0) - self._occ_baseline_rgb))
                    self._occ_color_change.append(diff)
        else:
            self._state.instruction = "Lower your hand — evaluating occlusion stability..."

        if elapsed >= total_dur:
            self._finalize_occlusion()

    def _finalize_occlusion(self) -> None:
        self._state.active = False
        self._state.completed = True

        base_s = float(np.mean(self._occ_baseline_spatial)) if self._occ_baseline_spatial else 25.0
        peak_s = float(np.percentile(self._occ_stress_spatial, 90)) if self._occ_stress_spatial else base_s
        peak_t = float(np.percentile(self._occ_stress_temporal, 90)) if self._occ_stress_temporal else 25.0
        spike = max(0.0, peak_s - base_s)

        reasons: list[str] = []
        if spike >= 20.0 or peak_t >= 70.0:
            risk = float(np.clip(62.0 + spike * 0.8, 65.0, 95.0))
            reasons.append(f"Face-mask occlusion glitch detected (spatial spike +{spike:.0f}, temporal {peak_t:.0f})")
            conf = 0.85
        else:
            risk = float(np.clip(20.0 + spike * 0.35, 10.0, 40.0))
            reasons.append("Natural hand occlusion response without mask artifacts")
            conf = 0.75

        self._state.risk_score = risk
        self._state.summary = reasons[0]
        self._last_completed_score = ModuleScore(
            name="Active Liveness",
            score=risk,
            confidence=conf,
            reasons=reasons,
            metrics={"occlusion_spike": spike, "occlusion_temporal_peak": peak_t},
        )
