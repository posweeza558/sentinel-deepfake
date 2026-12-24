"""Phase 4: Specialized DeepLiveCam Fine-Tuning (PEFT / LayerNorm + Classifier Tuning).

Key engineering safeguards:
  - Enforces strict Session/Subject-level train/validation splitting (zero frame leakage!)
  - Applies realistic webcam / Zoom / OBS compression & lighting augmentations
  - Uses LayerNorm + Classification Head tuning (GenD philosophy) so the model adapts to
    DeepLiveCam on a 6GB RTX 3050 without catastrophic forgetting of generalizable features.
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import random
import sys

import numpy as np
from PIL import Image, ImageEnhance
from sklearn.metrics import roc_auc_score, precision_recall_fscore_support
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoImageProcessor, AutoModelForImageClassification

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import DATA_DIR, MODELS_DIR, SentinelConfig
from sentinel.detectors.spatial import _resolve_fake_index


def random_compression_augment(img: Image.Image) -> Image.Image:
    """Simulate OBS / Zoom / WebRTC re-encoding, resize blur, and webcam exposure shifts."""
    if random.random() < 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    if random.random() < 0.5:
        img = ImageEnhance.Brightness(img).enhance(random.uniform(0.75, 1.25))
        img = ImageEnhance.Contrast(img).enhance(random.uniform(0.80, 1.25))
    if random.random() < 0.45:
        # Downscale-upscale simulating video call bandwidth drop
        w, h = img.size
        scale = random.uniform(0.55, 0.90)
        img = img.resize((max(32, int(w * scale)), max(32, int(h * scale))), Image.BILINEAR)
        img = img.resize((w, h), Image.BICUBIC)
    if random.random() < 0.65:
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=random.randint(45, 92))
        buf.seek(0)
        img = Image.open(buf).convert("RGB")
    return img


class SessionCropDataset(Dataset):
    def __init__(self, samples: list[tuple[Path, int]], processor, augment: bool = False) -> None:
        self.samples = samples
        self.processor = processor
        self.augment = augment

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.augment:
            img = random_compression_augment(img)
        inputs = self.processor(images=img, return_tensors="pt")
        pixel_values = inputs["pixel_values"].squeeze(0)
        return pixel_values, torch.tensor(label, dtype=torch.long)


def gather_sessions(data_root: Path, fake_idx: int) -> tuple[list[tuple[Path, int]], list[tuple[Path, int]]]:
    """Split strictly by session directory so train & val never share frames from the same recording."""
    real_idx = 1 - fake_idx
    train_samples: list[tuple[Path, int]] = []
    val_samples: list[tuple[Path, int]] = []

    for cls_name, cls_label in (("real", real_idx), ("fake", fake_idx)):
        cls_dir = data_root / cls_name
        if not cls_dir.exists():
            continue
        sessions = sorted([p for p in cls_dir.iterdir() if p.is_dir()])
        if not sessions:
            # Flat image directory fallback: split deterministically by contiguous blocks
            imgs = sorted(cls_dir.glob("*.jpg")) + sorted(cls_dir.glob("*.png"))
            split_i = max(1, int(len(imgs) * 0.8))
            train_samples.extend((p, cls_label) for p in imgs[:split_i])
            val_samples.extend((p, cls_label) for p in imgs[split_i:])
            continue

        random.Random(42).shuffle(sessions)
        n_val = max(1, int(round(len(sessions) * 0.25))) if len(sessions) >= 2 else 0
        val_sess = sessions[:n_val]
        train_sess = sessions[n_val:]

        for s in train_sess:
            imgs = sorted(s.glob("*.jpg")) + sorted(s.glob("*.png"))
            train_samples.extend((p, cls_label) for p in imgs)
        for s in val_sess:
            imgs = sorted(s.glob("*.jpg")) + sorted(s.glob("*.png"))
            val_samples.extend((p, cls_label) for p in imgs)

    return train_samples, val_samples


def main() -> int:
    parser = argparse.ArgumentParser(description="Fine-tune Sentinel Spatial Detector on Custom DeepLiveCam Dataset")
    parser.add_argument("--data-dir", type=str, default=str(DATA_DIR / "custom_live"))
    parser.add_argument("--base-model", type=str, default=SentinelConfig().spatial_model_id)
    parser.add_argument("--output-dir", type=str, default=str(MODELS_DIR / "sentinel_finetuned"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--full-finetune", action="store_true", help="Unfreeze entire backbone instead of LayerNorm+Head PEFT")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Train] Device: {device} | Base model: {args.base_model}")

    processor = AutoImageProcessor.from_pretrained(args.base_model)
    model = AutoModelForImageClassification.from_pretrained(args.base_model)
    fake_idx = _resolve_fake_index(getattr(model.config, "id2label", {0: "Fake", 1: "Real"}))

    train_samples, val_samples = gather_sessions(Path(args.data_dir), fake_idx=fake_idx)
    if len(train_samples) < 10:
        print(f"[ERROR] Not enough training images found in {args.data_dir} (found {len(train_samples)}).")
        print("Record real & fake sessions first with tools/record_dataset.py or the Dashboard Recorder.")
        return 1

    print(f"[Train] Samples: train={len(train_samples)}, val={len(val_samples)} (session-level split, fake_idx={fake_idx})")

    # Parameter-Efficient Fine-Tuning (LayerNorm + Classifier head) prevents overfitting
    if not args.full_finetune:
        for name, param in model.named_parameters():
            low = name.lower()
            is_trainable = ("classifier" in low) or ("layernorm" in low) or ("layer_norm" in low) or ("norm" in low)
            param.requires_grad = is_trainable

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"[Train] Trainable parameters: {trainable:,} / {total:,} ({trainable/total*100:.2f}%)")

    model.to(device)
    train_ds = SessionCropDataset(train_samples, processor, augment=True)
    val_ds = SessionCropDataset(val_samples, processor, augment=False) if val_samples else None

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0) if val_ds else None

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=1e-2)
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_auc = -1.0
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(pixel_values=x).logits
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.item()) * x.size(0)

        train_loss = running_loss / max(1, len(train_ds))

        if val_loader is not None:
            model.eval()
            y_true, y_prob = [], []
            with torch.inference_mode():
                for x, y in val_loader:
                    x = x.to(device)
                    probs = torch.softmax(model(pixel_values=x).logits.float(), dim=-1)
                    fake_p = probs[:, fake_idx].cpu().numpy()
                    y_prob.extend(fake_p.tolist())
                    y_true.extend((y.numpy() == fake_idx).astype(int).tolist())

            y_true_arr = np.array(y_true)
            y_prob_arr = np.array(y_prob)
            auc = float(roc_auc_score(y_true_arr, y_prob_arr)) if len(set(y_true)) == 2 else 0.0
            preds = (y_prob_arr >= 0.5).astype(int)
            prec, rec, f1, _ = precision_recall_fscore_support(y_true_arr, preds, average="binary", zero_division=0)
            print(
                f"Epoch {epoch}/{args.epochs} | loss={train_loss:.4f} | "
                f"val_AUC={auc:.4f} | P={prec:.3f} R={rec:.3f} F1={f1:.3f}"
            )
            if auc >= best_auc:
                best_auc = auc
                model.save_pretrained(out_dir)
                processor.save_pretrained(out_dir)
        else:
            print(f"Epoch {epoch}/{args.epochs} | loss={train_loss:.4f} (no separate val session)")
            model.save_pretrained(out_dir)
            processor.save_pretrained(out_dir)

    meta = {"base_model": args.base_model, "fake_idx": fake_idx, "best_val_auc": best_auc}
    (out_dir / "training_summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[Done] Saved fine-tuned model to {out_dir}")
    print(f"Next step: python tools/export_onnx.py --model-dir \"{out_dir}\"")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
