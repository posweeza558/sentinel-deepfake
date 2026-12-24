"""Export a HuggingFace or fine-tuned Spatial Detector to ONNX Runtime format
with embedded preprocessing metadata (fake_idx, mean, std).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import onnx
import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import MODELS_DIR, SentinelConfig
from sentinel.detectors.spatial import _resolve_fake_index


class LogitsWrapper(torch.nn.Module):
    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.model(pixel_values=pixel_values).logits


def main() -> int:
    parser = argparse.ArgumentParser(description="Export Sentinel Spatial Detector to ONNX")
    parser.add_argument(
        "--model-dir",
        type=str,
        default=SentinelConfig().spatial_model_id,
        help="HuggingFace model ID or local fine-tuned model directory",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(MODELS_DIR / "sentinel_spatial_custom.onnx"),
        help="Destination .onnx path",
    )
    parser.add_argument("--opset", type=int, default=18)
    args = parser.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[ONNX Export] Loading {args.model_dir}...")
    processor = AutoImageProcessor.from_pretrained(args.model_dir)
    try:
        model = AutoModelForImageClassification.from_pretrained(args.model_dir, attn_implementation="eager")
    except TypeError:
        model = AutoModelForImageClassification.from_pretrained(args.model_dir)
    model.eval().cpu()

    fake_idx = _resolve_fake_index(getattr(model.config, "id2label", {0: "Fake", 1: "Real"}))
    mean = getattr(processor, "image_mean", [0.5, 0.5, 0.5])
    std = getattr(processor, "image_std", [0.5, 0.5, 0.5])
    size_cfg = getattr(processor, "size", {"height": 224, "width": 224})
    img_size = int(size_cfg.get("height", size_cfg.get("shortest_edge", 224))) if isinstance(size_cfg, dict) else 224

    wrapper = LogitsWrapper(model).eval()
    dummy = torch.randn(2, 3, img_size, img_size, dtype=torch.float32)

    print(f"[ONNX Export] Exporting static batch=2 (2x3x{img_size}x{img_size}, fake_idx={fake_idx}) -> {out_path}")
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (dummy,),
            str(out_path),
            input_names=["pixel_values"],
            output_names=["logits"],
            opset_version=args.opset,
            do_constant_folding=True,
            external_data=True,
        )

    del wrapper, model, dummy

    # Embed preprocessing & label metadata + patch DirectML compatibility (allowzero=0, opset-17 ReduceMean)
    onnx_model = onnx.load(str(out_path), load_external_data=False)
    for node in onnx_model.graph.node:
        if node.op_type == "Reshape":
            for attr in node.attribute:
                if attr.name == "allowzero":
                    attr.i = 0
        elif node.op_type == "ReduceMean" and len(node.input) > 1:
            del node.input[1:]
            del node.attribute[:]
            node.attribute.append(onnx.helper.make_attribute("axes", [1]))
            node.attribute.append(onnx.helper.make_attribute("keepdims", 0))
    for op in onnx_model.opset_import:
        if op.domain in ("", "ai.onnx") and op.version == 18:
            op.version = 17

    meta_entries = {
        "fake_idx": str(fake_idx),
        "mean": ",".join(f"{float(m):.6f}" for m in mean),
        "std": ",".join(f"{float(s):.6f}" for s in std),
        "source_model": str(args.model_dir),
    }
    for k, v in meta_entries.items():
        p = onnx_model.metadata_props.add()
        p.key = k
        p.value = v
    onnx.save(onnx_model, str(out_path))
    print(f"[ONNX Export] Success! Saved ONNX with metadata -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
