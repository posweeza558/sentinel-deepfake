"""Module 1: Spatial Deepfake Detector (Pretrained SigLIP2 / ViT via PyTorch CUDA or ONNX Runtime).

Runs dual-crop batched inference (tight face + wide boundary context) to capture both
inner-face generation artifacts and DeepLiveCam blending boundaries.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image

from config import SentinelConfig
from sentinel.types import FaceROI, ModuleScore

try:
    import onnxruntime as ort
except ImportError:
    ort = None

# Lazy-loaded only if falling back from ONNX to PyTorch HuggingFace (saves >1GB RAM on Windows)
torch = None


def _ensure_torch():
    global torch
    if torch is None:
        try:
            import torch as _torch
            torch = _torch
        except ImportError:
            torch = None
    return torch


def _resolve_fake_index(id2label: dict) -> int:
    """Robustly locate the 'Fake / Deepfake / Manipulated / AI / Artificial' output logit index."""
    fake_tokens = ("fake", "deepfake", "manipulat", "spoof", "artificial", "synth", "ai")
    real_tokens = ("real", "authentic", "genuine", "natural", "human", "original")

    for raw_k, raw_v in id2label.items():
        idx = int(raw_k)
        label = str(raw_v).lower()
        if any(tok in label for tok in fake_tokens):
            return idx

    # If only 'real' matched, assume binary complement
    for raw_k, raw_v in id2label.items():
        idx = int(raw_k)
        label = str(raw_v).lower()
        if any(tok in label for tok in real_tokens):
            return 1 - idx

    return 0


class SpatialDetector:
    """Real pretrained neural deepfake classifier supporting PyTorch CUDA FP16 and ONNX Runtime."""

    def __init__(self, config: SentinelConfig) -> None:
        self.config = config
        self._backend: str = "unloaded"
        self._device_label: str = "CPU"
        self._load_error: Optional[str] = None

        # PyTorch HF state
        self._model = None
        self._processor = None
        self._torch_device = None
        self._use_fp16 = False
        self._fake_idx = 0

        # ONNX state
        self._ort_session = None
        self._ort_input_name = ""
        self._ort_mean = np.array([0.5, 0.5, 0.5], dtype=np.float32)
        self._ort_std = np.array([0.5, 0.5, 0.5], dtype=np.float32)
        self._ort_size = config.face_crop_size

        self._last_result: Optional[ModuleScore] = None
        self._loaded_model_name: str = ""

    @property
    def is_ready(self) -> bool:
        return self._backend in ("pytorch", "onnx")

    @property
    def backend_info(self) -> str:
        if self._backend == "onnx":
            return f"ONNX ({self._device_label}) [{Path(self.config.custom_onnx_path).name}]"
        if self._backend == "pytorch":
            prec = "FP16" if self._use_fp16 else "FP32"
            return f"PyTorch {prec} ({self._device_label}) [{self._loaded_model_name}]"
        return f"Unavailable ({self._load_error or 'not loaded'})"

    @property
    def device_label(self) -> str:
        return self._device_label

    def load(self, model_id: Optional[str] = None, force_hf: bool = False) -> bool:
        """Load custom ONNX model if present, otherwise load pretrained HuggingFace checkpoint."""
        self._load_error = None
        custom_onnx = Path(self.config.custom_onnx_path)

        if not force_hf and self.config.use_custom_onnx_if_exists and custom_onnx.exists():
            if self._load_onnx(custom_onnx):
                return True

        target_id = model_id or self.config.spatial_model_id
        return self._load_huggingface(target_id)

    def _load_onnx(self, onnx_path: Path) -> bool:
        if ort is None:
            self._load_error = "onnxruntime not installed"
            return False
        try:
            avail = ort.get_available_providers()
            providers = []
            if self.config.device != "cpu" and "CUDAExecutionProvider" in avail:
                providers.append("CUDAExecutionProvider")
                self._device_label = "CUDA (ONNX)"
            elif self.config.device != "cpu" and "DmlExecutionProvider" in avail:
                providers.append("DmlExecutionProvider")
                self._device_label = "DirectML GPU (ONNX)"
            else:
                self._device_label = "CPU (ONNX)"
            providers.append("CPUExecutionProvider")

            sess_opts = ort.SessionOptions()
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            if "DmlExecutionProvider" in providers:
                sess_opts.enable_mem_pattern = False
                sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            self._ort_session = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=providers)
            inp = self._ort_session.get_inputs()[0]
            self._ort_input_name = inp.name
            if len(inp.shape) == 4 and isinstance(inp.shape[2], int):
                self._ort_size = inp.shape[2]

            # Read metadata if exported by tools/export_onnx.py
            meta = self._ort_session.get_modelmeta().custom_metadata_map
            if "fake_idx" in meta:
                self._fake_idx = int(meta["fake_idx"])
            if "mean" in meta:
                self._ort_mean = np.array([float(x) for x in meta["mean"].split(",")], dtype=np.float32)
            if "std" in meta:
                self._ort_std = np.array([float(x) for x in meta["std"].split(",")], dtype=np.float32)

            self._backend = "onnx"
            self._loaded_model_name = onnx_path.name
            self._model = None
            # Warmup DirectML/CUDA shaders on dummy batch of 2
            dummy_bgr = np.zeros((self._ort_size, self._ort_size, 3), dtype=np.uint8)
            self._infer_onnx([dummy_bgr, dummy_bgr])
            return True
        except Exception as exc:
            self._load_error = f"ONNX load error: {exc}"
            return False

    def _load_huggingface(self, model_id: str) -> bool:
        if _ensure_torch() is None:
            self._load_error = "PyTorch not installed"
            return False
        try:
            from transformers import AutoImageProcessor, AutoModelForImageClassification

            if self.config.device == "cuda" or (self.config.device == "auto" and torch.cuda.is_available()):
                self._torch_device = torch.device("cuda")
                self._device_label = torch.cuda.get_device_name(0)
                self._use_fp16 = bool(self.config.use_fp16)
            else:
                self._torch_device = torch.device("cpu")
                self._device_label = "CPU"
                self._use_fp16 = False

            processor = AutoImageProcessor.from_pretrained(model_id)
            model = AutoModelForImageClassification.from_pretrained(model_id)
            model.eval()
            model.to(self._torch_device)
            if self._use_fp16:
                model.half()

            id2label = getattr(model.config, "id2label", {0: "Fake", 1: "Real"})
            self._fake_idx = _resolve_fake_index(id2label)
            self._processor = processor
            self._model = model
            self._ort_session = None
            self._backend = "pytorch"
            self._loaded_model_name = model_id

            # Warmup pass so first live frame doesn't stall
            dummy = Image.fromarray(np.zeros((224, 224, 3), dtype=np.uint8))
            self._infer_pytorch([dummy])
            return True
        except Exception as exc:
            self._load_error = str(exc)
            self._backend = "unloaded"
            return False

    def _infer_pytorch(self, pil_images: list[Image.Image]) -> np.ndarray:
        inputs = self._processor(images=pil_images, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self._torch_device, non_blocking=True)
        if self._use_fp16:
            pixel_values = pixel_values.half()

        with torch.inference_mode():
            outputs = self._model(pixel_values=pixel_values)
            probs = torch.softmax(outputs.logits.float(), dim=-1)
            fake_probs = probs[:, self._fake_idx].detach().cpu().numpy()
        return fake_probs

    def _infer_onnx(self, crops_bgr: list[np.ndarray]) -> np.ndarray:
        batch = []
        for bgr in crops_bgr:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if rgb.shape[0] != self._ort_size or rgb.shape[1] != self._ort_size:
                rgb = cv2.resize(rgb, (self._ort_size, self._ort_size), interpolation=cv2.INTER_LINEAR)
            arr = rgb.astype(np.float32) / 255.0
            arr = (arr - self._ort_mean) / self._ort_std
            arr = np.transpose(arr, (2, 0, 1))
            batch.append(arr)

        x = np.stack(batch, axis=0).astype(np.float32)
        logits = self._ort_session.run(None, {self._ort_input_name: x})[0]
        # Numerically stable softmax
        shifted = logits - np.max(logits, axis=-1, keepdims=True)
        exp_l = np.exp(shifted)
        probs = exp_l / np.sum(exp_l, axis=-1, keepdims=True)
        return probs[:, self._fake_idx]

    def analyze(self, roi: FaceROI, run_inference: bool = True) -> ModuleScore:
        """Analyze tight + wide face crops. Reuses cached result on skipped frames."""
        if not self.is_ready:
            return ModuleScore(
                name="Spatial AI",
                score=None,
                confidence=0.0,
                reasons=[f"Spatial model not loaded: {self._load_error or 'initializing'}"],
            )

        if not run_inference and self._last_result is not None:
            return self._last_result

        t0 = time.perf_counter()
        try:
            if self._backend == "onnx":
                fake_probs = self._infer_onnx([roi.tight_crop, roi.wide_crop])
            else:
                tight_pil = Image.fromarray(cv2.cvtColor(roi.tight_crop, cv2.COLOR_BGR2RGB))
                wide_pil = Image.fromarray(cv2.cvtColor(roi.wide_crop, cv2.COLOR_BGR2RGB))
                fake_probs = self._infer_pytorch([tight_pil, wide_pil])
        except Exception as exc:
            return ModuleScore(
                name="Spatial AI",
                score=None,
                confidence=0.0,
                reasons=[f"Spatial inference error: {exc}"],
            )

        latency_ms = (time.perf_counter() - t0) * 1000.0
        p_head = float(np.clip(fake_probs[0], 0.0, 1.0))      # margin 0.55 (head + jawline + boundary)
        p_portrait = float(np.clip(fake_probs[1], 0.0, 1.0))  # margin 0.90 (head + hair + shoulders + context)

        disagreement = abs(p_head - p_portrait)

        # Consensus-aware multi-scale fusion:
        # - Full-frame AI & strong fakes agree across both Head and Portrait views -> high score & confidence.
        # - Integrated laptop webcams with ISP skin smoothing can falsely spike close-up Head while Portrait
        #   stays authentic (<0.35); damp uncorroborated single-view spikes unless Temporal/Frequency confirm.
        if p_head >= 0.60 and p_portrait >= 0.60:
            fused_prob = 0.45 * p_head + 0.55 * p_portrait
            conf = float(np.clip(1.0 - 0.25 * disagreement, 0.75, 1.0))
        elif disagreement > 0.45 and p_portrait < 0.35:
            # Close-up spike contradicted by authentic portrait view -> reduce weight & confidence
            fused_prob = 0.28 * p_head + 0.72 * p_portrait
            conf = 0.45
        else:
            fused_prob = 0.45 * p_head + 0.55 * p_portrait
            conf = float(np.clip(0.95 - 0.50 * disagreement, 0.50, 0.95))

        score = fused_prob * 100.0

        reasons: list[str] = []
        if p_head >= 0.65 and p_portrait >= 0.65:
            reasons.append(
                f"Neural spatial detector flagged AI manipulation across both head ({p_head*100:.0f}%) "
                f"and portrait ({p_portrait*100:.0f}%) views"
            )
        elif p_head >= 0.65 and p_portrait < 0.35:
            reasons.append(
                f"Close-up skin anomaly ({p_head*100:.0f}%) not corroborated by portrait view ({p_portrait*100:.0f}%)"
            )
        elif p_head >= 0.65:
            reasons.append(f"Neural spatial classifier flagged manipulated face/jawline ({p_head*100:.0f}%)")
        elif p_portrait >= 0.65:
            reasons.append(f"Neural spatial classifier flagged synthetic portrait/context ({p_portrait*100:.0f}%)")

        result = ModuleScore(
            name="Spatial AI",
            score=score,
            confidence=conf,
            latency_ms=latency_ms,
            reasons=reasons,
            metrics={
                "p_fake_tight": p_head * 100.0,
                "p_fake_wide": p_portrait * 100.0,
                "crop_disagreement": disagreement * 100.0,
            },
        )
        self._last_result = result
        return result

    def reset(self) -> None:
        self._last_result = None
