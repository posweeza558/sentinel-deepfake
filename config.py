"""Central configuration for Sentinel Real-Time Deepfake Detection System."""

from dataclasses import dataclass, field
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
_D_CACHE = Path("D:/sentinel_cache")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
if _D_CACHE.exists():
    os.environ.setdefault("HF_HOME", str(_D_CACHE / "hf"))
    MODELS_DIR = _D_CACHE / "models"
else:
    MODELS_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = PROJECT_ROOT / "reports"


@dataclass
class SentinelConfig:
    # Spatial Neural Detector
    spatial_model_id: str = "prithivMLmods/Deepfake-Detect-Siglip2"
    available_models: list[str] = field(default_factory=lambda: [
        "prithivMLmods/Deepfake-Detect-Siglip2",
        "prithivMLmods/Deep-Fake-Detector-v2-Model",
        "Wvolf/ViT_Deepfake_Detection",
        "dima806/deepfake_vs_real_image_detection",
    ])
    custom_onnx_path: str = str(MODELS_DIR / "sentinel_spatial_custom.onnx")
    use_custom_onnx_if_exists: bool = True
    device: str = "auto"  # "auto" | "cuda" | "cpu"
    use_fp16: bool = True

    # Capture & Preprocessing
    camera_width: int = 1280
    camera_height: int = 720
    camera_fps_target: int = 30
    face_crop_size: int = 224
    face_margin_tight: float = 0.55  # Head + jawline + blending boundary (clamped, no reflect artifacts)
    face_margin_wide: float = 0.90   # Portrait context: head + hair + shoulders (catches full-frame AI)

    # Real-time Staggered Scheduling (RTX 3050 target: >=15 FPS AI, <500ms latency)
    spatial_interval_frames: int = 2
    frequency_interval_frames: int = 2
    temporal_window_size: int = 24  # 16-32 frames per spec

    # Quality Gate (triggers INSUFFICIENT_EVIDENCE instead of false alarms)
    min_face_size_px: int = 64
    min_brightness: float = 30.0
    max_brightness: float = 248.0
    min_sharpness_laplacian: float = 10.0
    min_frames_for_verdict: int = 6

    # Fusion Weights (Passive Mode)
    weight_spatial: float = 0.52
    weight_temporal: float = 0.26
    weight_frequency: float = 0.22

    # Fusion Weights (When Active Challenge Result Available)
    weight_spatial_active: float = 0.42
    weight_temporal_active: float = 0.20
    weight_frequency_active: float = 0.18
    weight_liveness_active: float = 0.20

    # Score Smoothing & Risk Thresholds (0-100 scale)
    ema_alpha: float = 0.25
    threshold_suspicious: float = 38.0
    threshold_manipulated: float = 65.0

    # Advisory Virtual Camera Detection
    virtual_cam_keywords: tuple[str, ...] = (
        "obs",
        "deep-live",
        "deeplive",
        "virtual",
        "manycam",
        "snap camera",
        "xsplit",
        "vcam",
        "unity",
        "splitcam",
        "youcam",
        "altercam",
        "chromacam",
        "nvidia broadcast",
    )
    virtual_cam_advisory_boost: float = 5.0  # Small advisory nudge, never sole proof


DEFAULT_CONFIG = SentinelConfig()
