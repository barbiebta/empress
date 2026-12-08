"""Native-resolution ArUco locator grids, uniform patterns, and module-ordering verification pattern."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .session import EmpressError, atomic_write_json

STEP_CANDIDATES: tuple[int, ...] = (40, 48, 56, 64, 72, 80, 96, 112, 128, 160, 192)
ARUCO_DICT_NAME = "DICT_5X5_1000"
ARUCO_MAX_MARKERS = 1000


def _axis_positions(length: int, marker_size: int, margin: int, step: int) -> list[int]:
    lo = margin
    hi = length - marker_size - margin
    if hi < lo:
        return []
    if hi == lo:
        return [lo]
    count = max(2, int(round((hi - lo) / float(step))) + 1)
    min_pitch = marker_size + 2 * margin + 2
    while count > 2 and (hi - lo) / float(count - 1) < min_pitch:
        count -= 1
    if (hi - lo) / float(max(count - 1, 1)) < min_pitch:
        return []
    return np.round(np.linspace(lo, hi, count)).astype(int).tolist()


def _grid_positions(width: int, height: int, marker_size: int, margin: int, step: int) -> tuple[list[int], list[int]]:
    return (
        _axis_positions(width, marker_size, margin, step),
        _axis_positions(height, marker_size, margin, step),
    )


def choose_locator_step(width: int, height: int, marker_size: int, margin: int) -> int:
    """Pick the smallest clean step so total ArUco markers fit within DICT_5X5_1000."""
    min_step = marker_size + 2 * margin + 4
    for step in STEP_CANDIDATES:
        if step < min_step:
            continue
        xs, ys = _grid_positions(width, height, marker_size, margin, step)
        if 4 <= len(xs) * len(ys) <= ARUCO_MAX_MARKERS:
            return step
    # Fallback dynamic step if wall is huge
    step = max(min_step, int(np.ceil(np.sqrt((width * height) / 900.0))))
    xs, ys = _grid_positions(width, height, marker_size, margin, step)
    if len(xs) * len(ys) < 4:
        raise EmpressError(f"Wall {width}x{height} too small for >=4 markers of size {marker_size}")
    if len(xs) * len(ys) > ARUCO_MAX_MARKERS:
        raise EmpressError(f"Unable to fit locator grid within {ARUCO_MAX_MARKERS} unique markers")
    return step


def generate_locator_pattern(
    layout: dict[str, Any],
    cell_px: int = 3,
    step: int | None = None,
    level: int = 160,
) -> tuple[Image.Image, dict[str, Any]]:
    """Generate native-resolution ArUco locator pattern (exact 7*cell_px sizing, <=1000 markers)."""
    width, height = int(layout["width"]), int(layout["height"])
    if cell_px < 2:
        raise EmpressError("cell_px must be >= 2 for crisp 7x7 ArUco markers")
    if not (16 <= level <= 255):
        raise EmpressError("level must be in [16, 255]")

    marker_size = 7 * cell_px
    margin = max(2, cell_px)

    if step is None:
        step = choose_locator_step(width, height, marker_size, margin)
    elif step < marker_size + 2 * margin + 2:
        raise EmpressError(f"step={step} too small for marker_size={marker_size} + margin={margin}")

    xs, ys = _grid_positions(width, height, marker_size, margin, step)
    total = len(xs) * len(ys)
    if total < 4:
        raise EmpressError(f"Only {total} markers fit on {width}x{height} with step={step}; need >= 4")
    if total > ARUCO_MAX_MARKERS:
        raise EmpressError(f"{total} markers exceed {ARUCO_MAX_MARKERS} unique IDs; increase step")

    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_1000)
    canvas = np.zeros((height, width), dtype=np.uint8)
    markers: list[dict[str, Any]] = []

    for y0 in ys:
        for x0 in xs:
            mid = len(markers)
            canvas[y0 - margin : y0 + marker_size + margin, x0 - margin : x0 + marker_size + margin] = level
            bits = cv2.aruco.generateImageMarker(dictionary, mid, marker_size)
            canvas[y0 : y0 + marker_size, x0 : x0 + marker_size] = np.round(
                bits.astype(np.float32) * (level / 255.0)
            ).astype(np.uint8)
            markers.append(
                {
                    "id": mid,
                    "corners": [
                        [x0 - 0.5, y0 - 0.5],
                        [x0 + marker_size - 0.5, y0 - 0.5],
                        [x0 + marker_size - 0.5, y0 + marker_size - 0.5],
                        [x0 - 0.5, y0 + marker_size - 0.5],
                    ],
                }
            )

    image = Image.fromarray(canvas, mode="L").convert("RGB")
    record = {
        "layout_hash": layout["hash"],
        "width": width,
        "height": height,
        "dictionary": ARUCO_DICT_NAME,
        "cell_px": cell_px,
        "marker_size": marker_size,
        "margin": margin,
        "step": step,
        "level": level,
        "markers": markers,
    }
    return image, record


def generate_uniform_pattern(width: int, height: int, rgb: tuple[int, int, int]) -> Image.Image:
    """Create a plain unlabeled uniform RGB pattern at native wall resolution."""
    return Image.new("RGB", (int(width), int(height)), tuple(int(c) for c in rgb))


def generate_module_verify_pattern(layout: dict[str, Any]) -> Image.Image:
    """Create a diagnostic pattern to visually confirm 1:1 pixel mapping and physical LDM order.

    Do NOT use this image for seam measurement (measurement_only=False).
    """
    width, height = int(layout["width"]), int(layout["height"])
    im = Image.new("RGB", (width, height), (20, 20, 20))
    draw = ImageDraw.Draw(im)

    # Group modules by receiver so cabinet borders stand out cleanly
    receivers: dict[str, list[dict[str, Any]]] = {}
    for mod in layout["modules"]:
        receivers.setdefault(str(mod["receiver"]), []).append(mod)

    for mod in layout["modules"]:
        x, y, w, h = mod["x"], mod["y"], mod["width"], mod["height"]
        draw.rectangle((x, y, x + w - 1, y + h - 1), outline=(90, 90, 90), width=1)
        # Top-left corner orientation tick
        draw.rectangle((x + 3, y + 3, x + 11, y + 11), fill=(0, 200, 120))
        draw.text((x + 15, y + 4), f"M{mod['id']}", fill=(220, 220, 220))
        draw.text((x + 6, y + 20), f"{x},{y}", fill=(140, 180, 255))

    for rid, mods in receivers.items():
        rx0 = min(m["x"] for m in mods)
        ry0 = min(m["y"] for m in mods)
        rx1 = max(m["x"] + m["width"] for m in mods) - 1
        ry1 = max(m["y"] + m["height"] for m in mods) - 1
        draw.rectangle((rx0, ry0, rx1, ry1), outline=(0, 210, 255), width=2)
        draw.text((rx0 + 6, ry1 - 16), rid[-5:], fill=(0, 210, 255))

    return im


def generate_pattern_pack(
    layout: dict[str, Any],
    output_dir: str | Path,
    cell_px: int = 3,
    step: int | None = None,
    level: int = 160,
) -> dict[str, Any]:
    """Write locator, uniform calibration/measurement patterns, and module-verify PNG to output_dir."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    w, h = int(layout["width"]), int(layout["height"])

    locator_img, locator_meta = generate_locator_pattern(layout, cell_px=cell_px, step=step, level=level)
    locator_img.save(out / "locator.png")
    atomic_write_json(out / "locator.json", locator_meta)

    uniforms = {
        "black": (0, 0, 0),
        "gray100": (100, 100, 100),
        "gray128": (128, 128, 128),
        "gray160": (160, 160, 160),
        "green120": (0, 120, 0),
        "white160": (160, 160, 160),
    }
    for name, color in uniforms.items():
        generate_uniform_pattern(w, h, color).save(out / f"{name}.png")

    generate_module_verify_pattern(layout).save(out / "module_verify.png")
    return locator_meta
