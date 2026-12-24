"""Shared data structures for the Sentinel detection pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional
import numpy as np


class RiskLevel(str, Enum):
    LIKELY_AUTHENTIC = "LIKELY AUTHENTIC"
    SUSPICIOUS = "SUSPICIOUS"
    LIKELY_MANIPULATED = "LIKELY MANIPULATED"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT EVIDENCE"
    NO_FACE = "NO FACE DETECTED"


class SourceType(str, Enum):
    WEBCAM = "webcam"
    SCREEN = "screen"
    VIDEO_FILE = "video_file"


@dataclass
class FaceBox:
    """Detected face bounding box and optional 5-point/dense landmarks."""
    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float = 1.0
    # 5 keypoints in original frame coordinates: [right_eye, left_eye, nose, right_mouth, left_mouth]
    landmarks_5: Optional[np.ndarray] = None
    # Estimated head pose (degrees)
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0

    @property
    def width(self) -> int:
        return max(0, self.x2 - self.x1)

    @property
    def height(self) -> int:
        return max(0, self.y2 - self.y1)

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) * 0.5, (self.y1 + self.y2) * 0.5)


@dataclass
class FaceROI:
    """Cropped face regions and quality metrics for a single frame."""
    box: FaceBox
    tight_crop: np.ndarray        # BGR 224x224 focused on face
    wide_crop: np.ndarray         # BGR 224x224 including blending boundary + outer skin/hair
    inner_mask: np.ndarray        # Binary mask (224x224) for inner swapped region (DeepLiveCam core)
    outer_ring_mask: np.ndarray   # Binary mask (224x224) for surrounding skin/neck/forehead ring
    brightness: float = 128.0
    sharpness: float = 100.0
    quality_ok: bool = True
    quality_issues: list[str] = field(default_factory=list)


@dataclass
class ModuleScore:
    """Output from a single forensic detection module."""
    name: str
    score: Optional[float]          # 0.0 (authentic) .. 100.0 (manipulated), None if unavailable/warming up
    confidence: float = 1.0         # 0.0 .. 1.0 reliability of this reading
    latency_ms: float = 0.0
    reasons: list[str] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)


@dataclass
class ActiveChallengeState:
    """Live state of an interactive active liveness / stress challenge."""
    active: bool = False
    challenge_type: str = "idle"     # "idle" | "head_turn" | "occlusion" | "illumination"
    instruction: str = ""
    progress: float = 0.0            # 0.0 .. 1.0
    screen_tint_bgr: Optional[tuple[int, int, int]] = None
    completed: bool = False
    risk_score: Optional[float] = None
    summary: str = ""


@dataclass
class Telemetry:
    """Real-time pipeline performance metrics."""
    capture_fps: float = 0.0
    ai_fps: float = 0.0
    total_latency_ms: float = 0.0
    spatial_ms: float = 0.0
    temporal_ms: float = 0.0
    frequency_ms: float = 0.0
    gpu_util_pct: float = 0.0
    gpu_mem_used_mb: float = 0.0
    gpu_mem_total_mb: float = 0.0
    cpu_util_pct: float = 0.0
    device_name: str = "CPU"
    dropped_frames: int = 0
    virtual_camera_warning: Optional[str] = None


@dataclass
class FrameAnalysis:
    """Complete result for one processed frame delivered to UI / logger."""
    timestamp: float
    frame_id: int
    frame_bgr: np.ndarray
    face_box: Optional[FaceBox]
    risk_score: Optional[float]      # 0..100 smoothed fused score
    raw_risk_score: Optional[float]
    risk_level: RiskLevel
    confidence: float                # 0..1
    spatial: ModuleScore
    temporal: ModuleScore
    frequency: ModuleScore
    liveness: ModuleScore
    challenge: ActiveChallengeState
    reasons: list[str]
    telemetry: Telemetry
    scene: Optional[ModuleScore] = None
    heatmap_overlay: Optional[np.ndarray] = None
