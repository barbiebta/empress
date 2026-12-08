"""Tests for uniform-only channels, dense uniform scorer, tone LUT, wall overlay + ticker, and stepper."""

from __future__ import annotations

import unittest

import cv2
import numpy as np

from empress.layout import normalize_layout
from empress.patches import (
    SEAM_FIELDS,
    channel_definitions,
    channel_vector_to_patch,
    patch_to_channel_vector,
)
from empress.patterns import generate_locator_pattern
from empress.registration import register_locator
from empress.uniform_meter import (
    DenseUniformScorer,
    UniformStepper,
    apply_tone_lut,
    fit_tone_lut,
    render_ticker_frame,
    render_wall_overlay,
)


def _layout_4x2() -> dict:
    mods = []
    for r in range(2):
        for c in range(4):
            mods.append(
                {
                    "receiver": f"r{c // 2}_{r}",
                    "id": str((c % 2) + 1),
                    "x": c * 96,
                    "y": r * 192,
                    "width": 96,
                    "height": 192,
                }
            )
    return normalize_layout({"width": 384, "height": 384, "modules": mods, "ordering_verified": True})


def _zero_patch(layout: dict) -> dict:
    receivers = {}
    for mod in layout["modules"]:
        r = receivers.setdefault(
            mod["receiver"],
            {"seams": {k: 0.0 for k in SEAM_FIELDS}, "ldms": {}},
        )
        r["ldms"][str(mod["id"])] = {"seams": {k: 0.0 for k in SEAM_FIELDS}}
    return {"dev": {"receivers": receivers}}


class UniformMeterTests(unittest.TestCase):
    def test_uniform_channel_mode_zeroes_gradients(self) -> None:
        layout = _layout_4x2()
        defs = channel_definitions(layout, allow_horizontal_gradient=False, allow_vertical_gradient=False)
        self.assertEqual(len(defs), len(layout["seams"]))
        self.assertTrue(all(d["end"] is None for d in defs))

        vec = [0.02 * ((i % 3) - 1) for i in range(len(defs))]
        patch = channel_vector_to_patch(
            _zero_patch(layout),
            vec,
            layout,
            allow_horizontal_gradient=False,
            allow_vertical_gradient=False,
        )
        for rdata in patch["dev"]["receivers"].values():
            for mdata in rdata["ldms"].values():
                s = mdata["seams"]
                for df in ("ld", "rd", "td", "bd"):
                    self.assertEqual(s[df], 0.0)
        rt = patch_to_channel_vector(
            patch,
            layout,
            allow_horizontal_gradient=False,
            allow_vertical_gradient=False,
        )
        self.assertEqual(len(rt), len(vec))
        for a, b in zip(rt, vec):
            self.assertAlmostEqual(a, b, places=5)

    def test_tone_lut_fit_and_extrapolation(self) -> None:
        lut = fit_tone_lut([(0, 10.0), (64, 40.0), (160, 120.0), (240, 180.0)], gamma=2.2)
        out = apply_tone_lut(np.array([10.0, 120.0, 220.0], dtype=np.float32), lut)
        self.assertAlmostEqual(float(out[0]), 0.0, places=5)
        self.assertAlmostEqual(float(out[1]), ((160.0 / 255.0) ** 2.2) * 255.0, places=3)
        self.assertGreater(float(out[2]), ((240.0 / 255.0) ** 2.2) * 255.0)

    def test_dense_scorer_stepper_and_wall_overlay(self) -> None:
        layout = _layout_4x2()
        loc_img, loc_meta = generate_locator_pattern(layout, cell_px=3, step=40, level=160)
        cam_w, cam_h = 1280, 960
        src = np.array([[0.0, 0.0], [384.0, 0.0], [384.0, 384.0], [0.0, 384.0]], dtype=np.float32)
        dst = np.array([[40.0, 40.0], [1240.0, 50.0], [1230.0, 910.0], [50.0, 900.0]], dtype=np.float32)
        H = cv2.getPerspectiveTransform(src, dst)

        black = np.full((cam_h, cam_w, 3), 18.0, dtype=np.float32)
        loc_cam = cv2.warpPerspective(np.asarray(loc_img, dtype=np.float32), H, (cam_w, cam_h)) + black
        mapping = register_locator(loc_cam, loc_meta, black_rgb=black)

        w, h = layout["width"], layout["height"]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        wall = np.full((h, w, 3), 160.0, dtype=np.float32)

        bright_sid = next(s["id"] for s in layout["seams"] if s["axis"] == "v" and s["pos"] == 192 and s["start"] == 0)
        dark_sid = next(s["id"] for s in layout["seams"] if s["axis"] == "h" and s["pos"] == 192 and s["start"] == 96)
        for s in layout["seams"]:
            span = float(s["span"])
            if s["axis"] == "v":
                along, off = yy - s["start"], xx - s["pos"] + 0.5
            else:
                along, off = xx - s["start"], yy - s["pos"] + 0.5
            amp = 0.06 if s["id"] == bright_sid else (-0.06 if s["id"] == dark_sid else 0.0)
            if amp != 0.0:
                prof = np.exp(-(off**2) / 4.5) * ((along >= 0) & (along < span))
                wall *= (1.0 + amp * prof)[:, :, None]

        cam_gray = cv2.warpPerspective(wall, H, (cam_w, cam_h)) + black
        scorer = DenseUniformScorer(mapping, layout)
        res = scorer.score(cam_gray, black_rgb=black, deadband=0.005)
        self.assertEqual(res["seams"][bright_sid]["verdict"], "too_bright")
        self.assertEqual(res["seams"][dark_sid]["verdict"], "too_dark")

        # Sign-flip stepper: step down bright seam, up dark seam, hold flat, halve on flip
        patch0 = _zero_patch(layout)
        st1, patch1, rows1 = UniformStepper.propose_step(None, res, patch0, layout, initial_step=0.03, min_step=0.0075, bound=0.25)
        by_id1 = {r["seam_id"]: r for r in rows1}
        self.assertAlmostEqual(by_id1[bright_sid]["delta"], -0.03, places=5)
        self.assertAlmostEqual(by_id1[dark_sid]["delta"], +0.03, places=5)

        # Simulate flip on bright_sid (was too_bright, now slightly too_dark) -> step halves to 0.015 and goes +0.015
        res_flip = res.copy()
        res_flip["seams"] = {k: dict(v) for k, v in res["seams"].items()}
        res_flip["seams"][bright_sid]["verdict"] = "too_dark"
        res_flip["seams"][bright_sid]["contrast"] = -0.01
        st2, _, rows2 = UniformStepper.propose_step(st1, res_flip, patch1, layout, initial_step=0.03, min_step=0.0075, bound=0.25)
        by_id2 = {r["seam_id"]: r for r in rows2}
        self.assertAlmostEqual(by_id2[bright_sid]["step_size"], 0.015, places=5)
        self.assertAlmostEqual(by_id2[bright_sid]["delta"], +0.015, places=5)
        self.assertEqual(st2["seams"][bright_sid]["flips"], 1)

        # Polarity guard holds if darken made seam much brighter
        res_bad = res.copy()
        res_bad["seams"] = {k: dict(v) for k, v in res["seams"].items()}
        res_bad["seams"][bright_sid]["contrast"] = float(res["seams"][bright_sid]["contrast"]) + 0.02
        _, _, rows_bad = UniformStepper.propose_step(st1, res_bad, patch1, layout, initial_step=0.03, min_step=0.0075, bound=0.25)
        self.assertEqual({r["seam_id"]: r for r in rows_bad}[bright_sid]["note"], "polarity_warn")
        self.assertAlmostEqual({r["seam_id"]: r for r in rows_bad}[bright_sid]["delta"], 0.0, places=5)

        # Wall overlay: multi-seam & single-seam keep seam center unobstructed at bg_level=140, ticker animates
        ov = render_wall_overlay(layout, res, bg_level=140, ticker_text="all rectangles owe me obedience", ticker_offset_px=0)
        self.assertEqual(ov.shape, (h, w, 3))
        # Physical seam pixels at x=192, y=96 remain clean background gray (140)
        self.assertTrue(np.all(ov[96, 192] == 140))

        ov_box = render_wall_overlay(layout, res, bg_level=140, single_seam_id=bright_sid)
        self.assertEqual(ov_box.shape, (h, w, 3))
        self.assertTrue(np.all(ov_box[96, 192] == 140))

        ov_tick2 = render_ticker_frame(ov, "all rectangles owe me obedience", offset_px=25)
        self.assertTrue(np.any(ov_tick2[-20:, :, :] != ov[-20:, :, :]))
        self.assertTrue(np.array_equal(ov_tick2[:-24], ov[:-24]))
