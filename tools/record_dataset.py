"""CLI Dataset Recorder for collecting Custom Live Real vs DeepLiveCam sessions.

Saves aligned tight & wide face crops grouped by (label / subject_session) along with
metadata.json to prevent frame leakage during train/val splitting.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import time

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import DATA_DIR, SentinelConfig
from sentinel.face_tracker import FaceTracker


def main() -> int:
    parser = argparse.ArgumentParser(description="Record Custom Live Real/DeepLiveCam Dataset")
    parser.add_argument("--label", required=True, choices=["real", "fake"])
    parser.add_argument("--subject", required=True, help="Participant ID (e.g. subject01)")
    parser.add_argument("--generator", default="webcam_real", help="e.g. webcam_real, deeplivecam_inswapper, deeplivecam_gfpgan, obs_vcam")
    parser.add_argument("--camera", type=int, default=0, help="Camera or Virtual Camera index")
    parser.add_argument("--video", type=str, default=None, help="Optional input video file instead of live camera")
    parser.add_argument("--seconds", type=float, default=15.0, help="Duration to record (camera mode)")
    parser.add_argument("--stride", type=int, default=3, help="Save every Nth detected face frame")
    args = parser.parse_args()

    cfg = SentinelConfig()
    tracker = FaceTracker(cfg)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_name = f"{args.subject}_{args.generator}_{ts}"
    out_dir = DATA_DIR / "custom_live" / args.label / session_name
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = {
        "label": args.label,
        "subject": args.subject,
        "generator": args.generator,
        "session_name": session_name,
        "created_at": datetime.now().isoformat(),
        "source": args.video if args.video else f"camera:{args.camera}",
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    cap = cv2.VideoCapture(args.video) if args.video else cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print(f"[ERROR] Failed to open capture source: {meta['source']}")
        return 1

    print(f"[Sentinel Recorder] Recording '{args.label}' -> {out_dir}")
    print("Tip: Vary head pose (left/right/up/down), expressions, and lighting. Press 'q' to stop early.")

    t0 = time.perf_counter()
    frame_idx = 0
    saved = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            frame_idx += 1
            roi = tracker.detect_and_extract(frame)

            if roi is not None and (frame_idx % max(1, args.stride) == 0):
                saved += 1
                cv2.imwrite(str(out_dir / f"tight_{saved:05d}.jpg"), roi.tight_crop)
                cv2.imwrite(str(out_dir / f"wide_{saved:05d}.jpg"), roi.wide_crop)

            # Live preview window
            vis = frame.copy()
            if roi is not None:
                b = roi.box
                cv2.rectangle(vis, (b.x1, b.y1), (b.x2, b.y2), (0, 220, 120), 2)
            elapsed = time.perf_counter() - t0
            cv2.putText(
                vis,
                f"REC {args.label.upper()} | Saved: {saved} | {elapsed:.1f}s",
                (16, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 0, 255),
                2,
            )
            cv2.imshow("Sentinel Dataset Recorder (Press Q to stop)", vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            if not args.video and elapsed >= args.seconds:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    print(f"[Done] Saved {saved} tight+wide face crop pairs to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
