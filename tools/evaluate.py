"""Phase 7: Reproducible Video-Level Benchmark & Evaluation Suite.

Evaluates Sentinel across real vs DeepLiveCam / OBS / compressed test videos and reports:
  Precision, Recall, FPR, F1, ROC-AUC, Mean Latency (ms), and Effective AI FPS.

Expected folder layout:
  <test_dir>/real/*.mp4
  <test_dir>/fake/*.mp4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import REPORTS_DIR, SentinelConfig
from sentinel.engine import SentinelEngine


def evaluate_video(engine: SentinelEngine, video_path: Path, max_frames: int = 120) -> dict:
    engine.reset_detectors()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {"video": str(video_path), "error": "cannot_open"}

    scores, spatial_s, temp_s, freq_s, latencies = [], [], [], [], []
    idx = 0
    while idx < max_frames:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        res = engine.process_single_frame(frame, idx, time.perf_counter(), idx)
        idx += 1
        if res.risk_score is not None:
            scores.append(res.risk_score)
        if res.spatial.score is not None:
            spatial_s.append(res.spatial.score)
        if res.temporal.score is not None:
            temp_s.append(res.temporal.score)
        if res.frequency.score is not None:
            freq_s.append(res.frequency.score)
        latencies.append(res.telemetry.total_latency_ms)
    cap.release()

    video_score = float(np.median(scores)) if scores else 50.0
    return {
        "video": video_path.name,
        "frames_evaluated": idx,
        "video_risk_score": round(video_score, 2),
        "spatial_median": round(float(np.median(spatial_s)), 2) if spatial_s else None,
        "temporal_median": round(float(np.median(temp_s)), 2) if temp_s else None,
        "frequency_median": round(float(np.median(freq_s)), 2) if freq_s else None,
        "mean_latency_ms": round(float(np.mean(latencies)), 2) if latencies else 0.0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Sentinel on Real vs Fake Test Videos")
    parser.add_argument("--test-dir", required=True, help="Directory containing real/ and fake/ video subfolders")
    parser.add_argument("--threshold", type=float, default=50.0, help="Decision threshold (0-100) for Fake")
    parser.add_argument("--max-frames", type=int, default=120, help="Max frames sampled per video")
    parser.add_argument("--model", type=str, default=None, help="Override Spatial model ID")
    args = parser.parse_args()

    cfg = SentinelConfig()
    if args.model:
        cfg.spatial_model_id = args.model

    engine = SentinelEngine(config=cfg)
    engine.load_models()

    root = Path(args.test_dir)
    exts = {".mp4", ".avi", ".mkv", ".mov", ".webm"}
    entries: list[tuple[Path, int]] = []
    for sub, lbl in (("real", 0), ("fake", 1)):
        d = root / sub
        if d.exists():
            for p in sorted(d.iterdir()):
                if p.suffix.lower() in exts:
                    entries.append((p, lbl))

    if not entries:
        print(f"[ERROR] No videos found under {root}/real and {root}/fake")
        return 1

    y_true, y_scores, details, all_lat = [], [], [], []
    for vpath, label in entries:
        info = evaluate_video(engine, vpath, max_frames=args.max_frames)
        info["true_label"] = "fake" if label == 1 else "real"
        info["predicted_label"] = "fake" if info.get("video_risk_score", 50.0) >= args.threshold else "real"
        details.append(info)
        y_true.append(label)
        y_scores.append(info.get("video_risk_score", 50.0) / 100.0)
        all_lat.append(info.get("mean_latency_ms", 0.0))
        print(
            f"  [{info['true_label'].upper():4s} -> {info['predicted_label'].upper():4s}] "
            f"{info['video']:32s} | Score={info['video_risk_score']:5.1f} "
            f"(S={info['spatial_median']}, T={info['temporal_median']}, F={info['frequency_median']}) "
            f"| {info['mean_latency_ms']:.1f}ms"
        )

    y_true_arr = np.array(y_true)
    y_score_arr = np.array(y_scores)
    y_pred_arr = (y_score_arr >= (args.threshold / 100.0)).astype(int)

    prec, rec, f1, _ = precision_recall_fscore_support(y_true_arr, y_pred_arr, average="binary", zero_division=0)
    auc = float(roc_auc_score(y_true_arr, y_score_arr)) if len(set(y_true)) == 2 else None

    tn, fp, fn, tp = (0, 0, 0, 0)
    if len(set(y_true)) == 2:
        tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    mean_lat = float(np.mean(all_lat)) if all_lat else 0.0
    eff_fps = 1000.0 / mean_lat if mean_lat > 0 else 0.0

    summary = {
        "videos_evaluated": len(entries),
        "threshold": args.threshold,
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "f1_score": round(float(f1), 4),
        "false_positive_rate": round(fpr, 4),
        "roc_auc": round(auc, 4) if auc is not None else None,
        "mean_latency_ms": round(mean_lat, 2),
        "effective_ai_fps": round(eff_fps, 1),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "per_video": details,
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = REPORTS_DIR / "evaluation_summary.json"
    out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== SENTINEL BENCHMARK SUMMARY ===")
    print(f"Precision : {summary['precision']:.4f}")
    print(f"Recall    : {summary['recall']:.4f}")
    print(f"F1 Score  : {summary['f1_score']:.4f}")
    print(f"FPR       : {summary['false_positive_rate']:.4f}")
    print(f"ROC-AUC   : {summary['roc_auc']}")
    print(f"Latency   : {summary['mean_latency_ms']:.1f} ms ({summary['effective_ai_fps']:.1f} FPS)")
    print(f"Saved -> {out_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
