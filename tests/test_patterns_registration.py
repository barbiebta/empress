"""Tests for native ArUco pattern generation and robust partial-view registration."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from empress.layout import normalize_layout
from empress.patterns import generate_locator_pattern, generate_pattern_pack
from empress.registration import points_in_hull, project_points, register_locator


def make_grid_layout(cols: int = 4, rows: int = 2, mw: int = 96, mh: int = 192) -> dict:
    mods = []
    for r in range(rows):
        for c in range(cols):
            mods.append(
                {
                    "receiver": f"r{c // 2}_{r}",
                    "id": str((c % 2) + 1),
                    "x": c * mw,
                    "y": r * mh,
                    "width": mw,
                    "height": mh,
                }
            )
    return normalize_layout({"width": cols * mw, "height": rows * mh, "modules": mods, "ordering_verified": True})


class PatternsAndRegistrationTests(unittest.TestCase):
    def test_3072x960_auto_step_and_exact_7x_sizing(self) -> None:
        mods = []
        for r in range(5):
            for c in range(32):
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
        layout = normalize_layout({"width": 3072, "height": 960, "modules": mods, "ordering_verified": True})
        img, meta = generate_locator_pattern(layout, cell_px=3)
        self.assertEqual(img.size, (3072, 960))
        self.assertEqual(meta["marker_size"], 21)
        self.assertLessEqual(len(meta["markers"]), 1000)
        self.assertGreaterEqual(len(meta["markers"]), 200)
        for m in meta["markers"]:
            xs = [c[0] for c in m["corners"]]
            ys = [c[1] for c in m["corners"]]
            self.assertGreaterEqual(min(xs), meta["margin"] - 0.5)
            self.assertGreaterEqual(min(ys), meta["margin"] - 0.5)
            self.assertLessEqual(max(xs), 3072 - meta["margin"] - 0.5)
            self.assertLessEqual(max(ys), 960 - meta["margin"] - 0.5)

        with tempfile.TemporaryDirectory() as tmp:
            pack_dir = Path(tmp) / "patterns"
            generate_pattern_pack(layout, pack_dir)
            self.assertTrue((pack_dir / "module_verify.png").exists())
            self.assertTrue((pack_dir / "gray160.png").exists())
            self.assertTrue((pack_dir / "locator.json").exists())

    def test_partial_view_warp_osd_and_outlier_rejection(self) -> None:
        layout = make_grid_layout(cols=6, rows=3, mw=96, mh=192)  # 576x576
        loc_img, loc_meta = generate_locator_pattern(layout, cell_px=3, step=48, level=170)
        loc_arr = np.asarray(loc_img, dtype=np.float32)

        # Partial view focusing on left-center region with perspective + radial barrel distortion
        cam_w, cam_h = 1600, 900
        src = np.array([[0.0, 0.0], [420.0, 0.0], [420.0, 520.0], [0.0, 520.0]], dtype=np.float32)
        dst = np.array([[120.0, 60.0], [1480.0, 90.0], [1440.0, 840.0], [90.0, 810.0]], dtype=np.float32)
        H_inv = cv2.getPerspectiveTransform(dst, src)

        yy, xx = np.mgrid[0:cam_h, 0:cam_w].astype(np.float32)
        nx = (xx - cam_w * 0.5) / (cam_w * 0.5)
        ny = (yy - cam_h * 0.5) / (cam_h * 0.5)
        r2 = nx * nx + ny * ny
        # Mild radial distortion
        xd = cam_w * 0.5 + (xx - cam_w * 0.5) * (1.0 + 0.015 * r2)
        yd = cam_h * 0.5 + (yy - cam_h * 0.5) * (1.0 + 0.015 * r2)
        pts = np.stack([xd.ravel(), yd.ravel()], axis=-1)[None, :, :]
        wall_uv = cv2.perspectiveTransform(pts, H_inv)[0].reshape(cam_h, cam_w, 2).astype(np.float32)

        warped = cv2.remap(loc_arr, wall_uv[..., 0], wall_uv[..., 1], cv2.INTER_LINEAR)
        black = np.full_like(warped, 24.0)
        rng = np.random.default_rng(7)
        captured = np.clip(warped + black + rng.normal(0.0, 1.2, warped.shape).astype(np.float32), 0, 255)

        # Inject Tenveo-style OSD text in top-left corner AND a false-positive ArUco marker (ID 999) at wrong location
        captured_u8 = captured.astype(np.uint8)
        cv2.putText(captured_u8, "IP: 192.168.0.206", (24, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_1000)
        bogus = cv2.aruco.generateImageMarker(dictionary, 999, 70)
        captured_u8[740:810, 1460:1530] = bogus[:, :, None]
        captured = captured_u8.astype(np.float32)

        mapping = register_locator(captured, loc_meta, black_rgb=black, max_error=3.0)
        self.assertIn(mapping["kind"], ("cubic", "quartic"))
        self.assertGreaterEqual(len(mapping["marker_ids"]), 30)
        self.assertLess(mapping["rms_error"], 1.5)
        self.assertLess(mapping["loo_rms_error"], 2.0)
        self.assertLess(mapping["loo_max_error"], 4.5)
        self.assertNotIn(999, mapping["marker_ids"])

        # Hull checks: inside covered left region vs far-right edge (x=570) outside partial view
        self.assertTrue(points_in_hull(mapping, [[192.0, 250.0]]))
        self.assertFalse(points_in_hull(mapping, [[570.0, 250.0]]))
        proj = project_points(mapping, [[192.0, 250.0]])
        self.assertEqual(proj.shape, (1, 2))


if __name__ == "__main__":
    unittest.main()
