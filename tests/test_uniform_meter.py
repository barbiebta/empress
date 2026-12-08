"""Tests for uniform-only channels, dense uniform scorer, tone LUT, wall overlay + ticker, and stepper."""

from __future__ import annotations

import unittest

import cv2
import numpy as np

from empress.cli import build_parser
from empress.layout import normalize_layout
from empress.patches import (
    SEAM_FIELDS,
    channel_definitions,
    channel_vector_to_patch,
    get_seam_endpoints,
    patch_to_channel_vector,
    set_seam,
)
from empress.patterns import generate_locator_pattern
from empress.registration import register_locator
from empress.uniform_meter import (
    DenseUniformScorer,
    UniformStepper,
    apply_tone_lut,
    fit_tone_lut,
    render_clean_seam_numbers_overlay,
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

    def test_stepper_preserves_uninspected_vertical_gradients_and_flattens_stepped(self) -> None:
        layout = _layout_4x2()
        v_seams = [s for s in layout["seams"] if s["axis"] == "v"]
        stepped_seam = v_seams[0]
        uninspected_seam = v_seams[1]

        patch0 = _zero_patch(layout)
        # Put manual vertical gradients on both vertical seams
        patch0 = set_seam(patch0, stepped_seam, -0.02, -0.06, allow_horizontal_gradient=False)
        patch0 = set_seam(patch0, uninspected_seam, -0.05, -0.09, allow_horizontal_gradient=False)

        inspection = {
            "seams": {
                stepped_seam["id"]: {
                    "valid": True,
                    "verdict": "too_bright",
                    "contrast": 0.02,
                    "agreement": "eye_only",
                },
                uninspected_seam["id"]: {
                    "valid": False,
                    "covered": False,
                },
            }
        }
        _, patch1, rows = UniformStepper.propose_step(
            None, inspection, patch0, layout, initial_step=0.03, bound=0.25
        )
        self.assertEqual(len(rows), 1)
        self.assertAlmostEqual(rows[0]["old"], -0.04, places=5)
        self.assertAlmostEqual(rows[0]["new"], -0.07, places=5)

        # Stepped seam becomes uniform (ld=rd=0) at new_val=-0.07
        stepped_pairs = get_seam_endpoints(patch1, stepped_seam)
        for s0, s1 in stepped_pairs:
            self.assertAlmostEqual(s0, -0.07, places=5)
            self.assertAlmostEqual(s1, -0.07, places=5)

        # Uninspected seam keeps its exact manual vertical gradient untouched
        untouched_pairs = get_seam_endpoints(patch1, uninspected_seam)
        for s0, s1 in untouched_pairs:
            self.assertAlmostEqual(s0, -0.05, places=5)
            self.assertAlmostEqual(s1, -0.09, places=5)

    def test_clean_examine_overlay_flat_step_damping_and_cli_parser(self) -> None:
        layout = _layout_4x2()
        seams = {s["id"]: {"valid": True, "covered": True, "verdict": "flat", "contrast": 0.0} for s in layout["seams"]}
        img = render_clean_seam_numbers_overlay(layout, {"seams": seams}, bg_level=160, text_level=184, font_size=10)
        self.assertEqual(img.shape, (layout["height"], layout["width"], 3))
        # Physical seam pixels stay flat 160; entire image is purely gray (R == G == B)
        self.assertTrue(np.all(img[96, 192] == 160))
        self.assertTrue(np.array_equal(img[:, :, 0], img[:, :, 1]))
        self.assertTrue(np.array_equal(img[:, :, 1], img[:, :, 2]))
        self.assertEqual(int(img.min()), 160)
        self.assertGreater(int(img.max()), 160)
        self.assertLessEqual(int(img.max()), 184)

        # Flat verdict halves step_size (bounded below by min_step) so subsequent nudges are fine
        sid = layout["seams"][0]["id"]
        patch0 = _zero_patch(layout)
        st1, _, _ = UniformStepper.propose_step(
            None, {"seams": seams}, patch0, layout, initial_step=0.03, min_step=0.001, bound=0.25
        )
        self.assertAlmostEqual(st1["seams"][sid]["step_size"], 0.015, places=6)

        args = build_parser().parse_args(
            [
                "converge-uniform",
                "--config",
                "c.json",
                "--session",
                "s",
                "--layout",
                "l.json",
                "--map",
                "m.json",
                "--output-dir",
                "out",
                "--patterns-dir",
                "pats",
                "--live",
            ]
        )
        self.assertEqual(args.command, "converge-uniform")
        self.assertEqual(args.exposure, 2)
        self.assertEqual(args.iris, 4)
        self.assertEqual(args.focus_abs, 2772)
        self.assertEqual(args.frames, 90)
        self.assertAlmostEqual(args.deadband, 0.0018)
