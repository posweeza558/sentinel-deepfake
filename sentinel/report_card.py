"""Visual Forensic Report Card Generator (DeepFakeCheck-inspired executive summary card).

Renders a shareable, high-resolution PNG report card with:
  - Dark executive header + circular risk score gauge (0-100) + disclaimer
  - Rounded white snapshot card with bounding box & timestamp
  - Structured KEY INDICATORS cards with HIGH / MEDIUM / LOW severity badges
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import textwrap
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from sentinel.types import FrameAnalysis, RiskLevel


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf"]
        if bold
        else ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf"]
    )
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _severity_palette(level: str) -> tuple[tuple[int, int, int], str]:
    lv = level.upper()
    if lv == "HIGH":
        return (239, 68, 68), "HIGH"
    if lv == "MEDIUM":
        return (245, 158, 11), "MEDIUM"
    return (16, 185, 129), "LOW"


def build_structured_indicators(analysis: FrameAnalysis) -> list[tuple[str, str]]:
    """Build plain-language HIGH / MEDIUM / LOW forensic indicator cards from live modules."""
    indicators: list[tuple[str, str]] = []

    # 1. Neural Spatial Signal (with honest supporting-evidence caveat)
    sp = analysis.spatial.score
    if sp is not None:
        if sp >= 65:
            p_h = analysis.spatial.metrics.get("p_fake_tight", sp)
            p_p = analysis.spatial.metrics.get("p_fake_wide", sp)
            indicators.append((
                "HIGH",
                f"Supporting neural vision-model signal (Head {p_h:.0f}%, Portrait {p_p:.0f}%). "
                "These are model observations and supporting signals, not independent conclusions.",
            ))
        elif sp >= 38:
            indicators.append((
                "MEDIUM",
                f"Moderate spatial neural anomaly ({sp:.0f}/100) detected; may reflect lighting/compression or partial manipulation.",
            ))
        else:
            indicators.append((
                "LOW",
                f"Neural spatial classifier found facial appearance consistent with authentic imagery ({sp:.0f}/100).",
            ))

    # 2. Temporal / Face-Swap Coherence
    tp = analysis.temporal.score
    if tp is not None:
        if tp >= 60:
            indicators.append((
                "HIGH",
                "Cross-frame temporal analysis reveals unnatural texture shimmer, optical-flow slip, "
                "or color-blending instability across the face contour typical of real-time face swapping.",
            ))
        elif tp >= 35:
            indicators.append((
                "MEDIUM",
                f"Mild inter-frame temporal variance observed ({tp:.0f}/100); continue monitoring during head movement.",
            ))
        else:
            indicators.append((
                "LOW",
                f"Cross-frame motion, texture continuity, and color blending remain naturally stable ({tp:.0f}/100).",
            ))

    # 3. Scene Sensor Physics & Blink/Talking-Head Analysis (captured in reasons / frequency / scene)
    for r in analysis.reasons:
        low = r.lower()
        if any(k in low for k in ("rigid background", "correlated background", "talking-head", "blink")):
            indicators.append(("HIGH", r))
        elif any(k in low for k in ("noise-floor", "sharpness", "fft", "chromatic gradient")):
            indicators.append(("MEDIUM", r))
        elif "virtual camera" in low:
            indicators.append(("MEDIUM", f"{r} (Advisory metadata signal — virtual camera drivers can also be used legitimately)."))

    # 4. Active Liveness result if executed
    lv = analysis.liveness.score
    if lv is not None and analysis.liveness.confidence >= 0.5:
        sev = "HIGH" if lv >= 65 else ("MEDIUM" if lv >= 38 else "LOW")
        msg = analysis.liveness.reasons[0] if analysis.liveness.reasons else f"Active challenge score: {lv:.0f}/100"
        indicators.append((sev, f"Active Stress Challenge: {msg}"))

    # Deduplicate, sort HIGH -> MEDIUM -> LOW, and keep top 4 clearest cards
    seen = set()
    unique: list[tuple[str, str]] = []
    for sev, txt in indicators:
        if txt not in seen:
            seen.add(txt)
            unique.append((sev, txt))
    order = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
    unique.sort(key=lambda item: order.get(item[0].upper(), 3))
    return unique[:4] if unique else [("LOW", "No significant spatial, temporal, or sensor-physics anomalies observed.")]


def generate_forensic_report_card(
    analysis: FrameAnalysis,
    output_path: Path,
    mean_risk_score: Optional[float] = None,
) -> Path:
    """Render a clean DeepFakeCheck-style PNG forensic summary card."""
    score = mean_risk_score if mean_risk_score is not None else (analysis.risk_score or 0.0)
    score_int = int(round(max(0.0, min(100.0, score))))

    if analysis.risk_level == RiskLevel.LIKELY_MANIPULATED or score >= 65:
        headline = "High AI or manipulation risk"
        accent = (239, 68, 68)
    elif analysis.risk_level == RiskLevel.SUSPICIOUS or score >= 38:
        headline = "Moderate manipulation risk"
        accent = (245, 158, 11)
    elif analysis.risk_level == RiskLevel.INSUFFICIENT_EVIDENCE:
        headline = "Insufficient visual evidence"
        accent = (148, 163, 184)
    else:
        headline = "Low AI or manipulation risk"
        accent = (16, 185, 129)

    indicators = build_structured_indicators(analysis)

    W = 920
    header_h = 310
    snap_card_h = 470
    ind_card_h = 152
    ind_gap = 20
    footer_h = 110
    H = header_h + snap_card_h + 70 + len(indicators) * (ind_card_h + ind_gap) + footer_h

    canvas = Image.new("RGB", (W, H), (244, 246, 250))
    draw = ImageDraw.Draw(canvas)

    # 1. Dark Navy Executive Header
    draw.rectangle([0, 0, W, header_h + 70], fill=(11, 17, 32))
    # Rounded light body sheet rising over header bottom
    draw.rounded_rectangle([0, header_h - 10, W, H], radius=34, fill=(244, 246, 250))

    f_brand = _load_font(28, bold=True)
    f_subbrand = _load_font(17, bold=True)
    f_tiny_caps = _load_font(14, bold=True)
    f_headline = _load_font(42, bold=True)
    f_disclaimer = _load_font(16, bold=False)
    f_ring = _load_font(20, bold=True)
    f_sec = _load_font(18, bold=True)
    f_badge = _load_font(17, bold=True)
    f_body = _load_font(18, bold=False)
    f_foot = _load_font(13, bold=False)

    # Brand Mark (top-left)
    draw.rounded_rectangle([46, 38, 96, 88], radius=12, fill=(16, 185, 129))
    draw.ellipse([58, 50, 84, 76], outline=(11, 17, 32), width=3)
    draw.ellipse([65, 57, 77, 69], fill=(11, 17, 32))
    draw.text((112, 36), "SENTINEL", font=f_brand, fill=(248, 250, 252))
    draw.text((112, 68), "DEEPFAKE CHECK", font=f_subbrand, fill=(52, 211, 153))

    # Circular Risk Ring (top-right)
    cx, cy, r = W - 96, 68, 50
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(30, 41, 59), width=7)
    sweep = int(360 * (score_int / 100.0))
    if sweep > 0:
        draw.arc([cx - r, cy - r, cx + r, cy + r], start=-90, end=-90 + sweep, fill=accent, width=7)
    ring_txt = f"{score_int}/100"
    tb = draw.textbbox((0, 0), ring_txt, font=f_ring)
    draw.text((cx - (tb[2] - tb[0]) / 2, cy - (tb[3] - tb[1]) / 2 - 2), ring_txt, font=f_ring, fill=accent)

    # Centered Headline
    lbl_top = "AI RISK LEVEL"
    tb0 = draw.textbbox((0, 0), lbl_top, font=f_tiny_caps)
    draw.text(((W - (tb0[2] - tb0[0])) / 2, 134), lbl_top, font=f_tiny_caps, fill=(148, 163, 184))

    tb1 = draw.textbbox((0, 0), headline, font=f_headline)
    draw.text(((W - (tb1[2] - tb1[0])) / 2, 162), headline, font=f_headline, fill=accent)

    disc = "Rule-based multi-layer forensic risk score, not a calibrated probability."
    tb2 = draw.textbbox((0, 0), disc, font=f_disclaimer)
    draw.text(((W - (tb2[2] - tb2[0])) / 2, 224), disc, font=f_disclaimer, fill=(148, 163, 184))

    # 2. Snapshot Card
    card_x1, card_y1, card_x2, card_y2 = 46, header_h + 18, W - 46, header_h + snap_card_h - 10
    draw.rounded_rectangle([card_x1, card_y1, card_x2, card_y2], radius=22, fill=(255, 255, 255), outline=(226, 232, 240), width=2)

    snap_bgr = analysis.frame_bgr.copy()
    if analysis.face_box is not None:
        b = analysis.face_box
        col_bgr = (accent[2], accent[1], accent[0])
        cv2.rectangle(snap_bgr, (b.x1, b.y1), (b.x2, b.y2), col_bgr, 3)

    snap_rgb = cv2.cvtColor(snap_bgr, cv2.COLOR_BGR2RGB)
    snap_pil = Image.fromarray(snap_rgb)
    max_w = (card_x2 - card_x1) - 44
    max_h = (card_y2 - card_y1) - 76
    snap_pil.thumbnail((max_w, max_h), Image.Resampling.LANCZOS)
    sx = card_x1 + ((card_x2 - card_x1) - snap_pil.width) // 2
    sy = card_y1 + 22
    canvas.paste(snap_pil, (sx, sy))

    snap_caption = f"ANALYSIS SNAPSHOT  •  {datetime.now().strftime('%Y/%m/%d %H:%M')}"
    tbc = draw.textbbox((0, 0), snap_caption, font=f_tiny_caps)
    draw.text(((W - (tbc[2] - tbc[0])) / 2, card_y2 - 36), snap_caption, font=f_tiny_caps, fill=(100, 116, 139))

    # 3. KEY INDICATORS Section
    y_cursor = card_y2 + 34
    draw.text((48, y_cursor), "KEY INDICATORS", font=f_sec, fill=(15, 23, 42))
    y_cursor += 34

    for sev, text in indicators:
        col, badge = _severity_palette(sev)
        draw.rounded_rectangle(
            [46, y_cursor, W - 46, y_cursor + ind_card_h],
            radius=18,
            fill=(255, 255, 255),
            outline=(226, 232, 240),
            width=2,
        )
        # Warning icon badge
        ic_x, ic_y = 88, y_cursor + 46
        draw.ellipse([ic_x - 18, ic_y - 18, ic_x + 18, ic_y + 18], outline=col, width=3)
        draw.text((ic_x - 4, ic_y - 12), "!", font=f_badge, fill=col)

        draw.text((126, y_cursor + 24), badge, font=f_badge, fill=col)

        wrapped = textwrap.wrap(text, width=64)[:4]
        ty = y_cursor + 54
        for line in wrapped:
            draw.text((126, ty), line, font=f_body, fill=(51, 65, 85))
            ty += 24

        y_cursor += ind_card_h + ind_gap

    # 4. Footer
    foot1 = "SENTINEL — KKU HACKATHON 2026 (DIGITAL TRUST: AI & CYBERSECURITY)"
    foot2 = "AI Forensic Analysis for Reference Only. Not Legal Evidence."
    tf1 = draw.textbbox((0, 0), foot1, font=f_tiny_caps)
    tf2 = draw.textbbox((0, 0), foot2, font=f_foot)
    draw.text(((W - (tf1[2] - tf1[0])) / 2, H - 72), foot1, font=f_tiny_caps, fill=(30, 41, 59))
    draw.text(((W - (tf2[2] - tf2[0])) / 2, H - 46), foot2, font=f_foot, fill=(148, 163, 184))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(str(output_path), format="PNG")
    return output_path
