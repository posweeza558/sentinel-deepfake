"""Entrypoint for Sentinel — Real-Time Deepfake & Face-Swap Detection Desktop App."""

from __future__ import annotations

import argparse
import sys

from PySide6.QtWidgets import QApplication

from config import SentinelConfig
from sentinel.ui.main_window import SentinelMainWindow


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sentinel Real-Time Deepfake Detection Dashboard")
    parser.add_argument("--model", type=str, default=None, help="HuggingFace model ID for Spatial Detector")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--no-autoload", action="store_true", help="Skip auto-loading Spatial model on startup")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = SentinelConfig()
    if args.model:
        cfg.spatial_model_id = args.model
    cfg.device = args.device

    app = QApplication(sys.argv)
    app.setApplicationName("Sentinel Deepfake Detection")
    win = SentinelMainWindow(config=cfg, auto_load_model=not args.no_autoload)
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
