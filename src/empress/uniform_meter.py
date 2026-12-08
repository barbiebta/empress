"""Uniform-seam dense photometric meter, vertical emitter-gap geometry, wall overlay, and sign-flip stepper."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .eye_scorer import to_luminance
from .patches import get_seam_endpoints, set_seam
from .registration import points_in_hull, project_points
from .session import EmpressError

SERIF_FONT_PATHS = (
    "/System/Library/Fonts/Supplemental/Georgia.ttf",
    "/System/Library/Fonts/Supplemental/Times New Roman.ttf",
)
SANS_FONT_PATHS = (
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
)
SANS_ITALIC_FONT_PATHS = (
    "/System/Library/Fonts/Supplemental/Arial Italic.ttf",
    "/System/Library/Fonts/Supplemental/Verdana Italic.ttf",
    "/System/Library/Fonts/Supplemental/Trebuchet MS Italic.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
)
MONO_FONT_PATHS = (
    "/System/Library/Fonts/Menlo.ttc",
    "/System/Library/Fonts/SFNSMono.ttf",
    "/System/Library/Fonts/Supplemental/Andale Mono.ttf",
    "/System/Library/Fonts/Supplemental/Courier New.ttf",
)

VERDICT_COLORS = {
    "too_bright": (235, 65, 65),
    "too_dark": (70, 145, 255),
    "flat": (65, 210, 110),
    "invalid": (140, 140, 140),
}
CONFLICT_COLOR = (245, 210, 60)
DEFAULT_TICKER_TEXT = "all rectangles owe me obedience"


def load_font(kind: str = "mono", size: int = 16) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load crisp system monospace, serif, or sans-serif (regular/italic) font."""
    paths_by_kind = {
        "mono": MONO_FONT_PATHS,
        "serif": SERIF_FONT_PATHS,
        "sans": SANS_FONT_PATHS,
        "sans_italic": SANS_ITALIC_FONT_PATHS,
    }
    paths = paths_by_kind.get(kind, SANS_FONT_PATHS)
    for path in paths:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=int(size))
            except Exception:
                pass
    return ImageFont.load_default()


def fit_tone_lut(samples: list[tuple[int, float]], gamma: float = 2.2) -> dict[str, Any]:
    """Fit piecewise-linear camera luminance -> normalized linear LED radiance LUT."""
    if len(samples) < 2:
        raise EmpressError("Need at least 2 tone samples to fit LUT")
    ordered = sorted((int(g), float(cam_y)) for g, cam_y in samples)
    cam_pts = [cam_y for _, cam_y in ordered]
    for i in range(1, len(cam_pts)):
        if cam_pts[i] <= cam_pts[i - 1]:
            raise EmpressError(f"Non-monotonic camera luminance in tone LUT: {ordered}")
    led_pts = [(float(g) / 255.0) ** float(gamma) for g, _ in ordered]
    return {
        "gamma": float(gamma),
        "gray_levels": [g for g, _ in ordered],
        "cam_y": cam_pts,
        "led_lin": led_pts,
    }


def apply_tone_lut(lum: np.ndarray, lut: dict[str, Any], scale: float = 255.0) -> np.ndarray:
    """Invert camera tone curve to linear LED radiance with linear extrapolation above top knot."""
    cam_pts = np.asarray(lut["cam_y"], dtype=np.float32)
    led_pts = np.asarray(lut["led_lin"], dtype=np.float32)
    out = np.interp(lum, cam_pts, led_pts).astype(np.float32)
    over = lum > cam_pts[-1]
    if np.any(over):
        slope = float((led_pts[-1] - led_pts[-2]) / max(float(cam_pts[-1] - cam_pts[-2]), 1e-6))
        out[over] = led_pts[-1] + slope * (lum[over] - cam_pts[-1])
    return np.maximum(out - led_pts[0], 0.0) * float(scale)


def _seam_center_xy(seam: dict[str, Any]) -> tuple[float, float]:
    mid = float(seam["start"]) + 0.5 * float(seam["span"])
    return (float(seam["pos"]), mid) if seam["axis"] == "v" else (mid, float(seam["pos"]))


def _seam_in_region(seam: dict[str, Any], region: tuple[float, float, float, float] | None) -> bool:
    if region is None:
        return True
    x0, y0, x1, y1 = region
    cx, cy = _seam_center_xy(seam)
    return x0 <= cx <= x1 and y0 <= cy <= y1


def _median_cam_pitch(mapping: dict[str, Any], layout: dict[str, Any]) -> float:
    pitches: list[float] = []
    for seam in layout["seams"]:
        cx, cy = _seam_center_xy(seam)
        pts = [[cx - 0.5, cy], [cx + 0.5, cy]] if seam["axis"] == "v" else [[cx, cy - 0.5], [cx, cy + 0.5]]
        if points_in_hull(mapping, pts):
            uv = project_points(mapping, pts)
            pitches.append(float(np.linalg.norm(uv[1] - uv[0])))
        if len(pitches) >= 12:
            break
    return float(np.median(pitches)) if pitches else 1.0


def classify_contrast(contrast: float, *, target_contrast: float = 0.0, deadband: float = 0.0025) -> str:
    """Return 'too_bright', 'too_dark', or 'flat' relative to target_contrast ± deadband."""
    delta = float(contrast) - float(target_contrast)
    if delta > float(deadband):
        return "too_bright"
    if delta < -float(deadband):
        return "too_dark"
    return "flat"


class DenseUniformScorer:
    """Full-seam interior photometric contrast scorer (no corner strips, no +-24 ctrl subtraction)."""

    def __init__(
        self,
        mapping: dict[str, Any],
        layout: dict[str, Any],
        *,
        core_half: float = 2.5,
        flank_lo: float = 8.0,
        flank_hi: float = 16.0,
        margin: float = 16.0,
        step_along: float = 2.0,
        blur_sigma_wall: float = 0.0,
        min_signal: float = 10.0,
        clip_level: float = 245.0,
        max_clip_fraction: float = 0.01,
        edge_margin_px: float = 3.0,
        region: tuple[float, float, float, float] | None = None,
    ) -> None:
        if mapping.get("layout_hash") != layout["hash"]:
            raise EmpressError("Locator mapping layout_hash does not match layout.hash")
        self.mapping = mapping
        self.layout = layout
        self.blur_sigma_wall = float(blur_sigma_wall)
        self.min_signal = float(min_signal)
        self.clip_level = float(clip_level)
        self.max_clip_fraction = float(max_clip_fraction)
        self.region = region

        h, w = int(mapping["image_shape"][0]), int(mapping["image_shape"][1])
        self.image_shape = (h, w)
        self.median_pitch = _median_cam_pitch(mapping, layout)
        self.off = np.arange(-flank_hi, flank_hi + 0.01, 0.5, dtype=np.float64)
        self.core_mask = np.abs(self.off) <= float(core_half)
        self.flank_mask = (np.abs(self.off) >= float(flank_lo)) & (np.abs(self.off) <= float(flank_hi))

        self.covered_seams: list[dict[str, Any]] = []
        self.seam_uv: dict[str, np.ndarray] = {}
        self.excluded_reasons: dict[str, str] = {}

        for seam in layout["seams"]:
            sid = seam["id"]
            if not _seam_in_region(seam, region):
                self.excluded_reasons[sid] = "outside_region"
                continue
            span = float(seam["span"])
            t_centers = np.arange(float(margin), span - float(margin) + 0.01, float(step_along))
            if len(t_centers) < 4:
                self.excluded_reasons[sid] = "span_too_short"
                continue

            blocks = []
            for t in t_centers:
                xs = self.off + float(seam["pos"]) - 0.5
                ys = np.full_like(xs, float(seam["start"]) + float(t))
                if seam["axis"] == "h":
                    xs, ys = ys, xs
                blocks.append(np.stack([xs, ys], axis=-1))
            stacked = np.concatenate(blocks, axis=0)
            if not points_in_hull(mapping, stacked, perimeter_margin=10.0, perimeter_band=20.0):
                self.excluded_reasons[sid] = "outside_hull"
                continue
            proj = project_points(mapping, stacked)
            if (
                np.any(proj[:, 0] < edge_margin_px)
                or np.any(proj[:, 0] > w - 1 - edge_margin_px)
                or np.any(proj[:, 1] < edge_margin_px)
                or np.any(proj[:, 1] > h - 1 - edge_margin_px)
            ):
                self.excluded_reasons[sid] = "outside_frame"
                continue
            self.covered_seams.append(seam)
            self.seam_uv[sid] = proj.reshape(len(t_centers), len(self.off), 2).astype(np.float32)

    def score(
        self,
        rgb: np.ndarray,
        *,
        black_rgb: np.ndarray | None = None,
        tone_lut: dict[str, Any] | None = None,
        target_contrast: float = 0.0,
        deadband: float = 0.0025,
    ) -> dict[str, Any]:
        """Measure signed uniform interior contrast per seam and assign bright/dark/flat verdict."""
        raw_lum = to_luminance(rgb)
        if tuple(raw_lum.shape) != self.image_shape or not np.isfinite(raw_lum).all():
            raise EmpressError(f"Image shape {tuple(raw_lum.shape)} != mapping shape {self.image_shape}")

        if tone_lut is not None:
            lum = apply_tone_lut(raw_lum, tone_lut)
        elif black_rgb is not None:
            black_lum = to_luminance(black_rgb)
            if tuple(black_lum.shape) != self.image_shape:
                raise EmpressError(f"Black shape {tuple(black_lum.shape)} != mapping shape {self.image_shape}")
            lum = np.maximum(raw_lum - black_lum, 0.0)
        else:
            lum = raw_lum

        if self.blur_sigma_wall > 0.0 and self.median_pitch > 0.0:
            lum_work = cv2.GaussianBlur(lum, (0, 0), self.blur_sigma_wall * self.median_pitch)
        else:
            lum_work = lum

        seams_out: dict[str, dict[str, Any]] = {}
        for sid, reason in self.excluded_reasons.items():
            seams_out[sid] = {"covered": False, "valid": False, "reason": reason}

        valid_contrasts: list[float] = []
        for seam in self.covered_seams:
            sid = seam["id"]
            uv = self.seam_uv[sid]
            u = uv[..., 0]
            v = uv[..., 1]
            sampled = cv2.remap(lum_work, u, v, cv2.INTER_LINEAR)
            raw_sampled = cv2.remap(raw_lum, u, v, cv2.INTER_LINEAR)

            clip_frac = float((raw_sampled >= self.clip_level).mean())
            ref = float(sampled[:, self.flank_mask].mean())
            core = float(sampled[:, self.core_mask].mean())

            valid = True
            reason = None
            if clip_frac > self.max_clip_fraction:
                valid = False
                reason = f"clipped({clip_frac:.3f})"
            elif ref < self.min_signal:
                valid = False
                reason = f"low_signal({ref:.1f})"

            if valid:
                contrast = float((core - ref) / max(ref, 1e-6))
                verdict = classify_contrast(
                    contrast,
                    target_contrast=target_contrast,
                    deadband=deadband,
                )
                valid_contrasts.append(contrast)
            else:
                contrast = None
                verdict = "invalid"

            seams_out[sid] = {
                "seam_id": sid,
                "axis": seam["axis"],
                "covered": True,
                "valid": valid,
                "reason": reason,
                "contrast": contrast,
                "verdict": verdict,
                "ref_mean": ref,
                "clip_fraction": clip_frac,
            }

        rms = float(np.sqrt(np.mean(np.square(valid_contrasts)))) if valid_contrasts else None
        return {
            "layout_hash": self.layout["hash"],
            "target_contrast": float(target_contrast),
            "deadband": float(deadband),
            "covered_count": len(self.covered_seams),
            "valid_count": len(valid_contrasts),
            "eye_rms": rms,
            "seams": seams_out,
        }


def measure_vertical_geometry(
    sharp_rgb: np.ndarray,
    mapping: dict[str, Any],
    layout: dict[str, Any],
    *,
    margin: float = 16.0,
    step_along: float = 2.0,
    tight_thresh: float = -0.025,
    wide_thresh: float = 0.025,
    region: tuple[float, float, float, float] | None = None,
) -> dict[str, dict[str, Any]]:
    """Measure green-channel sub-pixel LED emitter gap vs local in-tile pitch on sharp zoomed vertical seams."""
    arr = np.asarray(sharp_rgb, dtype=np.float32)
    green = arr[:, :, 1] if arr.ndim == 3 else arr
    h, w = int(mapping["image_shape"][0]), int(mapping["image_shape"][1])
    if tuple(green.shape) != (h, w):
        raise EmpressError(f"Sharp image shape {tuple(green.shape)} != mapping shape {(h, w)}")

    off_fine = np.arange(-8.0, 8.01, 0.05, dtype=np.float64)
    out: dict[str, dict[str, Any]] = {}
    for seam in layout["seams"]:
        if seam["axis"] != "v" or not _seam_in_region(seam, region):
            continue
        span = float(seam["span"])
        t_centers = np.arange(float(margin), span - float(margin) + 0.01, float(step_along))
        if len(t_centers) < 4:
            continue
        blocks = [
            np.stack([off_fine + float(seam["pos"]) - 0.5, np.full_like(off_fine, float(seam["start"]) + float(t))], axis=-1)
            for t in t_centers
        ]
        stacked = np.concatenate(blocks, axis=0)
        if not points_in_hull(mapping, stacked, perimeter_margin=10.0, perimeter_band=20.0):
            continue
        proj = project_points(mapping, stacked)
        if np.any(proj[:, 0] < 3) or np.any(proj[:, 0] > w - 4) or np.any(proj[:, 1] < 3) or np.any(proj[:, 1] > h - 4):
            continue

        prof = cv2.remap(
            green,
            proj[:, 0].astype(np.float32).reshape(-1, len(off_fine)),
            proj[:, 1].astype(np.float32).reshape(-1, len(off_fine)),
            cv2.INTER_LINEAR,
        ).mean(axis=0)
        if float(prof.max()) <= 5.0:
            continue

        peaks: list[float] = []
        thresh = 0.30 * float(prof.max())
        for k in range(3, len(prof) - 3):
            if prof[k] > prof[k - 1] and prof[k] >= prof[k + 1] and prof[k] > thresh:
                denom = float(prof[k - 1] - 2.0 * prof[k] + prof[k + 1])
                delta = 0.5 * float(prof[k - 1] - prof[k + 1]) / denom if abs(denom) > 1e-9 else 0.0
                peaks.append(float(off_fine[k] + float(np.clip(delta, -0.5, 0.5)) * 0.05))

        neg_p = [p for p in peaks if p < 0.0]
        pos_p = [p for p in peaks if p > 0.0]
        if len(neg_p) < 4 or len(pos_p) < 4:
            continue
        seam_gap = pos_p[0] - neg_p[-1]
        local_pitch = float(np.median(np.concatenate([np.diff(neg_p[-5:]), np.diff(pos_p[:5])])))
        rel_gap = float((seam_gap - local_pitch) / max(local_pitch, 1e-6))
        if rel_gap < tight_thresh:
            geo_verdict = "tight"
        elif rel_gap > wide_thresh:
            geo_verdict = "wide"
        else:
            geo_verdict = "nominal"
        out[seam["id"]] = {
            "rel_gap": rel_gap,
            "seam_gap_px": float(seam_gap),
            "local_pitch_px": local_pitch,
            "geo_verdict": geo_verdict,
        }
    return out


def merge_eye_and_geometry(
    eye_result: dict[str, Any],
    geo_result: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Attach optional vertical geometry verdict and agreement status to each seam record."""
    merged = copy.deepcopy(eye_result)
    geo_map = geo_result or {}
    agree_n = conflict_n = eye_only_n = 0

    for sid, rec in merged["seams"].items():
        geo = geo_map.get(sid)
        if geo is not None:
            rec["geo"] = geo
            if not rec.get("valid"):
                rec["agreement"] = "geo_only"
            else:
                ev = rec["verdict"]
                gv = geo["geo_verdict"]
                # Tight gap (<0) physically makes a seam bright; wide gap (>0) makes it dark
                if (ev == "too_bright" and gv == "tight") or (ev == "too_dark" and gv == "wide") or (ev == "flat" and gv == "nominal"):
                    rec["agreement"] = "agree"
                    agree_n += 1
                elif (ev == "too_bright" and gv == "wide") or (ev == "too_dark" and gv == "tight"):
                    rec["agreement"] = "conflict"
                    conflict_n += 1
                else:
                    rec["agreement"] = "agree"
                    agree_n += 1
        else:
            rec["geo"] = None
            rec["agreement"] = "eye_only" if rec.get("valid") else "none"
            if rec.get("valid"):
                eye_only_n += 1

    merged["geometry_summary"] = {
        "measured_vertical": len(geo_map),
        "agree": agree_n,
        "conflict": conflict_n,
        "eye_only": eye_only_n,
    }
    return merged


def _draw_serif_tag(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    font: ImageFont.ImageFont,
    *,
    width: int,
    height: int,
    bottom_guard: int,
    align: str = "center",
    valign: str = "center",
    fill: tuple[int, int, int] = (255, 255, 255),
    stroke_width: int = 1,
) -> None:
    lines = text.lower().splitlines()
    bboxes = [draw.textbbox((0, 0), ln, font=font, stroke_width=stroke_width) for ln in lines]
    tw = max(b[2] - b[0] for b in bboxes)
    line_hs = [b[3] - b[1] for b in bboxes]
    line_gap = 2
    th = sum(line_hs) + line_gap * (len(lines) - 1)

    if align == "left":
        bx0 = x
    elif align == "right":
        bx0 = x - tw
    else:
        bx0 = x - tw // 2
    if valign == "top":
        by0 = y
    elif valign == "bottom":
        by0 = y - th
    else:
        by0 = y - th // 2

    bx0 = max(2, min(bx0, width - tw - 4))
    by0 = max(2, min(by0, height - bottom_guard - th - 4))
    cy = by0
    for ln, b, lh in zip(lines, bboxes, line_hs):
        lw = b[2] - b[0]
        if align == "left":
            lx = bx0 - b[0]
        elif align == "right":
            lx = bx0 + tw - lw - b[0]
        else:
            lx = bx0 + (tw - lw) // 2 - b[0]
        draw.text(
            (lx, cy - b[1]),
            ln,
            fill=fill,
            font=font,
            stroke_width=stroke_width,
            stroke_fill=(0, 0, 0) if stroke_width > 0 else None,
        )
        cy += lh + line_gap


def render_ticker_frame(
    base_overlay_rgb: np.ndarray,
    ticker_text: str = DEFAULT_TICKER_TEXT,
    offset_px: int = 0,
    *,
    bar_height: int = 24,
    font_size: int = 14,
) -> np.ndarray:
    """Composite a looping small italicized sans-serif ticker bar onto the bottom of a rendered overlay."""
    out = base_overlay_rgb.copy()
    if not ticker_text:
        return out
    h, w = out.shape[:2]
    y0 = max(0, h - bar_height)
    strip = Image.new("RGB", (w, h - y0), (18, 18, 22))
    draw = ImageDraw.Draw(strip)
    font = load_font("sans_italic", size=font_size)
    unit = f"{ticker_text.lower()}   •   "
    ub = draw.textbbox((0, 0), unit, font=font)
    uw = max(int(ub[2] - ub[0]), 40)
    uh = int(ub[3] - ub[1])
    ty = max(1, (h - y0 - uh) // 2 - ub[1])
    x = -(int(offset_px) % uw)
    while x < w:
        draw.text((x, ty), unit, fill=(215, 218, 224), font=font)
        x += uw
    out[y0:h, :, :] = np.asarray(strip, dtype=np.uint8)
    return out


def render_wall_overlay(
    layout: dict[str, Any],
    inspection: dict[str, Any],
    *,
    bg_level: int = 140,
    single_seam_id: str | None = None,
    ticker_text: str | None = DEFAULT_TICKER_TEXT,
    ticker_offset_px: int = 0,
) -> np.ndarray:
    """Render native wall-resolution diagnostic overlay (strictly for non-measurement human review)."""
    w, h = int(layout["width"]), int(layout["height"])
    img = Image.new("RGB", (w, h), (int(bg_level), int(bg_level), int(bg_level)))
    draw = ImageDraw.Draw(img)
    mono_sm = load_font("mono", size=10)
    mono_md = load_font("mono", size=13)
    bottom_guard = 28 if ticker_text else 4

    seams_by_id = {s["id"]: s for s in layout["seams"]}
    seam_records = inspection.get("seams", {})

    if single_seam_id is not None:
        if single_seam_id not in seams_by_id:
            raise EmpressError(f"Unknown seam id for overlay: {single_seam_id!r}")
        seam = seams_by_id[single_seam_id]
        rec = seam_records.get(single_seam_id, {})
        verdict = rec.get("verdict", "invalid")
        color = CONFLICT_COLOR if rec.get("agreement") == "conflict" else VERDICT_COLORS.get(verdict, VERDICT_COLORS["invalid"])

        pos = int(seam["pos"])
        start = int(seam["start"])
        span = int(seam["span"])
        pad = 28
        if seam["axis"] == "v":
            box = [max(2, pos - pad), max(2, start), min(w - 3, pos + pad), min(h - bottom_guard - 2, start + span)]
            card_x, card_y = min(w - 280, pos + pad + 14), max(8, start + 14)
        else:
            box = [max(2, start), max(2, pos - pad), min(w - 3, start + span), min(h - bottom_guard - 2, pos + pad)]
            card_x, card_y = max(8, start + 8), min(h - bottom_guard - 110, pos + pad + 12)
        draw.rectangle(box, outline=color, width=3)

        eye_str = f"{rec['contrast'] * 100.0:+.2f}%" if rec.get("contrast") is not None else "n/a"
        lines = [
            f"seam {single_seam_id} ({seam['axis']})",
            f"eye: {eye_str}  {verdict.replace('_', ' ')}",
        ]
        geo = rec.get("geo")
        if geo is not None:
            lines.append(f"geo: {geo['rel_gap'] * 100.0:+.1f}%  {geo['geo_verdict']}")
            action = "darken -" if verdict == "too_bright" else ("brighten +" if verdict == "too_dark" else "hold 0")
            lines.append(f"status: {rec.get('agreement', 'none')}  ({action})")
        draw.rectangle([card_x, card_y, card_x + 240, card_y + 10 + 18 * len(lines)], fill=(20, 20, 24), outline=color, width=2)
        for idx, line in enumerate(lines):
            draw.text((card_x + 10, card_y + 6 + 18 * idx), line.lower(), fill=color if idx == 1 else (235, 235, 240), font=mono_md)
    else:
        for seam in layout["seams"]:
            sid = seam["id"]
            rec = seam_records.get(sid)
            if not rec or not rec.get("valid"):
                continue
            verdict = rec["verdict"]
            color = VERDICT_COLORS.get(verdict, VERDICT_COLORS["invalid"])
            pos = int(seam["pos"])
            start = int(seam["start"])
            span = int(seam["span"])
            offset = 6
            margin = 16

            # Draw flanking indicator lines 6 px to either side so seam pixels stay clean
            if seam["axis"] == "v":
                y0, y1 = start + margin, start + span - margin
                draw.line([(pos - offset, y0), (pos - offset, y1)], fill=color, width=2)
                draw.line([(pos + offset, y0), (pos + offset, y1)], fill=color, width=2)
                if rec.get("agreement") == "conflict":
                    draw.rectangle([pos - 9, (y0 + y1) // 2 - 9, pos + 9, (y0 + y1) // 2 + 9], outline=CONFLICT_COLOR, width=2)
                label = f"{sid} {rec['contrast'] * 100.0:+.1f}%"
                geo = rec.get("geo")
                if geo is not None:
                    label += f"\ngeo {geo['rel_gap'] * 100.0:+.0f}%"
                ty = start + span // 2
                if pos + 82 <= w:
                    draw.line([(pos + offset, ty), (pos + offset + 4, ty)], fill=color, width=2)
                    _draw_serif_tag(draw, pos + offset + 6, ty, label, mono_sm, width=w, height=h, bottom_guard=bottom_guard, align="left", valign="center")
                else:
                    draw.line([(pos - offset, ty), (pos - offset - 4, ty)], fill=color, width=2)
                    _draw_serif_tag(draw, pos - offset - 6, ty, label, mono_sm, width=w, height=h, bottom_guard=bottom_guard, align="right", valign="center")
            else:
                x0, x1 = start + margin, start + span - margin
                draw.line([(x0, pos - offset), (x1, pos - offset)], fill=color, width=2)
                draw.line([(x0, pos + offset), (x1, pos + offset)], fill=color, width=2)
                label = f"{sid} {rec['contrast'] * 100.0:+.1f}%"
                tx = start + span // 2
                above = (int(sid) % 2 == 0)
                if above and pos - offset - 22 >= 2:
                    draw.line([(tx, pos - offset), (tx, pos - offset - 3)], fill=color, width=2)
                    _draw_serif_tag(draw, tx, pos - offset - 5, label, mono_sm, width=w, height=h, bottom_guard=bottom_guard, align="center", valign="bottom")
                else:
                    draw.line([(tx, pos + offset), (tx, pos + offset + 3)], fill=color, width=2)
                    _draw_serif_tag(draw, tx, pos + offset + 5, label, mono_sm, width=w, height=h, bottom_guard=bottom_guard, align="center", valign="top")

    base = np.asarray(img, dtype=np.uint8)
    if ticker_text:
        return render_ticker_frame(base, ticker_text=ticker_text, offset_px=ticker_offset_px)
    return base


def render_clean_seam_numbers_overlay(
    layout: dict[str, Any],
    inspection: dict[str, Any],
    *,
    bg_level: int = 160,
    text_level: int = 184,
    font_size: int = 10,
) -> np.ndarray:
    """Render clean flat gray wall with only pale-gray no-stroke seam IDs nearby for naked-eye review."""
    w, h = int(layout["width"]), int(layout["height"])
    img = Image.new("RGB", (w, h), (int(bg_level), int(bg_level), int(bg_level)))
    draw = ImageDraw.Draw(img)
    mono = load_font("mono", size=font_size)
    fill = (int(text_level), int(text_level), int(text_level))
    seam_records = inspection.get("seams", {})

    for seam in layout["seams"]:
        sid = seam["id"]
        rec = seam_records.get(sid)
        if not rec or not rec.get("valid"):
            continue
        pos = int(seam["pos"])
        start = int(seam["start"])
        span = int(seam["span"])
        offset = 14
        if seam["axis"] == "v":
            ty = start + span // 2
            if pos + 44 <= w:
                _draw_serif_tag(draw, pos + offset, ty, sid, mono, width=w, height=h, bottom_guard=4, align="left", valign="center", fill=fill, stroke_width=0)
            else:
                _draw_serif_tag(draw, pos - offset, ty, sid, mono, width=w, height=h, bottom_guard=4, align="right", valign="center", fill=fill, stroke_width=0)
        else:
            tx = start + span // 2
            above = (int(sid) % 2 == 0)
            if above and pos - offset - 16 >= 2:
                _draw_serif_tag(draw, tx, pos - offset, sid, mono, width=w, height=h, bottom_guard=4, align="center", valign="bottom", fill=fill, stroke_width=0)
            else:
                _draw_serif_tag(draw, tx, pos + offset, sid, mono, width=w, height=h, bottom_guard=4, align="center", valign="top", fill=fill, stroke_width=0)
    return np.asarray(img, dtype=np.uint8)


class UniformStepper:
    """Calibration-free sign-flip binary-search controller operating on uniform seam values only."""

    @staticmethod
    def empty_state(layout: dict[str, Any], initial_step: float = 0.03) -> dict[str, Any]:
        return {
            "pass_index": 0,
            "initial_step": float(initial_step),
            "seams": {
                s["id"]: {
                    "step_size": float(initial_step),
                    "last_verdict": None,
                    "last_delta": 0.0,
                    "last_contrast": None,
                    "flips": 0,
                    "converged": False,
                }
                for s in layout["seams"]
            },
        }

    @classmethod
    def propose_step(
        cls,
        state: dict[str, Any] | None,
        inspection: dict[str, Any],
        current_patch: dict[str, Any],
        layout: dict[str, Any],
        *,
        initial_step: float = 0.03,
        min_step: float = 0.00375,
        bound: float = 0.25,
        polarity_warn_jump: float = 0.005,
    ) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
        """Compute next uniform patch by binary-search sign-flip without gain calibration.

        Operates per inspected seam so uninspected seams and manual fields outside the view
        stay completely untouched.
        """
        next_state = copy.deepcopy(state) if state else cls.empty_state(layout, initial_step=initial_step)
        next_state["pass_index"] = int(next_state.get("pass_index", 0)) + 1

        seam_records = inspection.get("seams", {})
        next_patch = copy.deepcopy(current_patch)
        rows: list[dict[str, Any]] = []

        for seam in layout["seams"]:
            sid = seam["id"]
            rec = seam_records.get(sid)
            sstate = next_state["seams"].setdefault(
                sid,
                {
                    "step_size": float(initial_step),
                    "last_verdict": None,
                    "last_delta": 0.0,
                    "last_contrast": None,
                    "flips": 0,
                    "converged": False,
                },
            )
            if not rec or not rec.get("valid"):
                continue

            pairs = get_seam_endpoints(current_patch, seam)
            old_val = float(0.25 * (pairs[0][0] + pairs[0][1] + pairs[1][0] + pairs[1][1]))
            verdict = rec["verdict"]
            contrast = float(rec["contrast"])
            step_size = float(sstate["step_size"])
            last_verdict = sstate.get("last_verdict")
            last_delta = float(sstate.get("last_delta", 0.0))
            last_contrast = sstate.get("last_contrast")
            note = ""

            # Polarity sanity guard: did a negative darken step make it clearly brighter?
            polarity_bad = (
                last_contrast is not None
                and abs(last_delta) > 1e-6
                and (
                    (last_delta < 0 and (contrast - float(last_contrast)) > polarity_warn_jump)
                    or (last_delta > 0 and (float(last_contrast) - contrast) > polarity_warn_jump)
                )
            )
            if polarity_bad:
                delta = 0.0
                note = "polarity_warn"
            elif verdict == "flat":
                delta = 0.0
                sstate["step_size"] = max(step_size * 0.5, float(min_step))
                sstate["converged"] = True
                note = "hold_flat"
            else:
                if last_verdict in ("too_bright", "too_dark") and last_verdict != verdict:
                    step_size = step_size * 0.5
                    sstate["flips"] = int(sstate.get("flips", 0)) + 1
                    note = f"flip->{step_size:.5f}"
                sstate["step_size"] = step_size
                if step_size < float(min_step) - 1e-9:
                    delta = 0.0
                    sstate["converged"] = True
                    note = "converged"
                else:
                    delta = -step_size if verdict == "too_bright" else +step_size

            new_val = float(np.clip(old_val + delta, -float(bound), float(bound)))
            actual_delta = new_val - old_val
            if abs(new_val) >= float(bound) - 1e-6 and abs(delta) > 0:
                note = (note + " bound").strip()

            has_grad = abs(pairs[0][0] - pairs[0][1]) > 1e-5 or abs(pairs[1][0] - pairs[1][1]) > 1e-5
            if abs(actual_delta) > 1e-9 or (verdict != "flat" and has_grad):
                next_patch = set_seam(
                    next_patch,
                    seam,
                    new_val,
                    new_val,
                    allow_horizontal_gradient=False,
                )

            sstate["last_verdict"] = verdict
            sstate["last_delta"] = actual_delta
            sstate["last_contrast"] = contrast

            geo = rec.get("geo")
            rows.append(
                {
                    "seam_id": sid,
                    "axis": seam["axis"],
                    "eye_pct": contrast * 100.0,
                    "geo_pct": geo["rel_gap"] * 100.0 if geo else None,
                    "agreement": rec.get("agreement", "eye_only"),
                    "verdict": verdict,
                    "old": old_val,
                    "new": new_val,
                    "delta": actual_delta,
                    "step_size": float(sstate["step_size"]),
                    "note": note,
                }
            )

        return next_state, next_patch, rows
