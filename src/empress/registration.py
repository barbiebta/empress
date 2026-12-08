"""Robust partial-view ArUco registration with quartic/cubic lens modeling and LOO verification."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from .session import EmpressError


def _to_luminance(rgb: np.ndarray) -> np.ndarray:
    arr = np.asarray(rgb, dtype=np.float32)
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3 and arr.shape[2] >= 3:
        return 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
    raise EmpressError(f"Expected 2D or 3-channel image, got shape {arr.shape}")


def _poly_basis(points: np.ndarray, origin: list[float] | np.ndarray, scale: float, degree: int) -> np.ndarray:
    pts = (np.asarray(points, dtype=np.float64) - np.asarray(origin, dtype=np.float64)) / float(scale)
    x = pts[:, 0]
    y = pts[:, 1]
    cols = []
    for d in range(degree + 1):
        for i in range(d + 1):
            cols.append((x ** (d - i)) * (y ** i))
    return np.stack(cols, axis=-1)


def project_points(mapping: dict[str, Any], points: np.ndarray | list[list[float]]) -> np.ndarray:
    """Project wall-pixel coordinates into camera-pixel coordinates."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise EmpressError(f"Expected Nx2 points, got {pts.shape}")
    kind = mapping["kind"]
    if kind in ("cubic", "quartic"):
        degree = 4 if kind == "quartic" else 3
        basis = _poly_basis(pts, mapping["norm_origin"], mapping["norm_scale"], degree=degree)
        return basis @ np.asarray(mapping["coefficients"], dtype=np.float64)
    if kind == "homography":
        H = np.asarray(mapping["homography"], dtype=np.float64)
        return cv2.perspectiveTransform(pts.astype(np.float32)[None, :, :], H)[0].astype(np.float64)
    raise EmpressError(f"Unsupported mapping kind: {kind!r}")


def points_in_hull(
    mapping: dict[str, Any],
    points: np.ndarray | list[list[float]],
    perimeter_margin: float = 0.0,
    perimeter_band: float = 20.0,
) -> bool:
    """Return True iff every wall-space point lies inside the detected marker convex hull.

    When perimeter_margin > 0, points within `perimeter_band` wall pixels of the outer wall
    edges (0 or width/height) may lie up to `perimeter_margin` wall pixels outside the
    outermost perimeter marker border so perimeter-touching seams remain measurable when
    perimeter markers are detected.
    """
    hull = np.asarray(mapping["hull"], dtype=np.float32)
    w = float(mapping["width"])
    h = float(mapping["height"])
    for x, y in np.asarray(points, dtype=np.float64):
        xf, yf = float(x), float(y)
        dist = cv2.pointPolygonTest(hull, (xf, yf), True)
        if dist >= 0.0:
            continue
        near_border = (
            xf < perimeter_band
            or xf > w - perimeter_band
            or yf < perimeter_band
            or yf > h - perimeter_band
        )
        if not (perimeter_margin > 0.0 and near_border and dist >= -float(perimeter_margin)):
            return False
    return True


def _fit_model(wall_pts: np.ndarray, cam_pts: np.ndarray, marker_count: int) -> dict[str, Any]:
    origin = wall_pts.min(axis=0)
    scale = float(max(np.ptp(wall_pts, axis=0).max(), 1.0))
    if marker_count >= 25:
        B4 = _poly_basis(wall_pts, origin, scale, degree=4)
        if np.linalg.matrix_rank(B4) >= 15:
            coeffs = np.linalg.lstsq(B4, cam_pts, rcond=None)[0]
            return {
                "kind": "quartic",
                "norm_origin": origin.tolist(),
                "norm_scale": scale,
                "coefficients": coeffs.tolist(),
            }
    if marker_count >= 13:
        B3 = _poly_basis(wall_pts, origin, scale, degree=3)
        if np.linalg.matrix_rank(B3) >= 10:
            coeffs = np.linalg.lstsq(B3, cam_pts, rcond=None)[0]
            return {
                "kind": "cubic",
                "norm_origin": origin.tolist(),
                "norm_scale": scale,
                "coefficients": coeffs.tolist(),
            }
    H, _ = cv2.findHomography(wall_pts, cam_pts, 0)
    if H is None:
        raise ValueError("Degenerate homography")
    return {"kind": "homography", "homography": H.tolist()}


def _register_at_sigma(
    gray_u8: np.ndarray,
    pattern: dict[str, Any],
    max_error: float,
    detector_sigma: float,
) -> dict[str, Any]:
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_CONTOUR
    params.adaptiveThreshWinSizeMin = 5
    params.adaptiveThreshWinSizeMax = 151
    params.adaptiveThreshWinSizeStep = 10
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_1000)
    detector = cv2.aruco.ArucoDetector(dictionary, params)

    img = gray_u8 if detector_sigma <= 0 else cv2.GaussianBlur(gray_u8, (0, 0), detector_sigma)
    corners, ids, _ = detector.detectMarkers(img)
    if ids is None or len(ids) == 0:
        raise ValueError("No ArUco markers detected")

    flat_ids = ids.ravel()
    known = {int(m["id"]): m for m in pattern["markers"]}
    counts: dict[int, int] = {}
    for raw_id in flat_ids:
        mid = int(raw_id)
        if mid in known:
            counts[mid] = counts.get(mid, 0) + 1

    unique_indices = [k for k, raw_id in enumerate(flat_ids) if counts.get(int(raw_id), 0) == 1]
    if len(unique_indices) < 4:
        raise ValueError(f"Only {len(unique_indices)} unique known markers detected; need >= 4")

    cand_ids = [int(flat_ids[k]) for k in unique_indices]
    cand_wall = np.array([known[mid]["corners"] for mid in cand_ids], dtype=np.float64).reshape(-1, 2)
    cand_cam = np.array([corners[k] for k in unique_indices], dtype=np.float64).reshape(-1, 2)

    # Wide RANSAC homography solely strips gross false-positive markers without clipping wide-angle edges.
    ransac_thresh = max(35.0, 10.0 * float(max_error))
    _, mask = cv2.findHomography(cand_wall, cand_cam, cv2.RANSAC, ransacReprojThreshold=ransac_thresh)
    if mask is None:
        raise ValueError("RANSAC homography failed")
    inlier_markers = mask.ravel().astype(bool).reshape(len(cand_ids), 4).all(axis=1)
    inlier_idx = np.flatnonzero(inlier_markers)
    rejected_ids = [cand_ids[i] for i in np.flatnonzero(~inlier_markers)]

    if len(inlier_idx) < 4:
        raise ValueError(f"Only {len(inlier_idx)} markers survived RANSAC outlier rejection; need >= 4")

    inlier_ids = [cand_ids[i] for i in inlier_idx]
    wall_pts = np.array([known[mid]["corners"] for mid in inlier_ids], dtype=np.float64).reshape(-1, 2)
    cam_pts = np.array([corners[unique_indices[i]] for i in inlier_idx], dtype=np.float64).reshape(-1, 2)

    # Iterative polynomial residual pruning (up to 2 rounds)
    model = _fit_model(wall_pts, cam_pts, len(inlier_ids))
    for _ in range(2):
        pred = project_points(model, wall_pts)
        marker_max = np.linalg.norm(pred - cam_pts, axis=1).reshape(len(inlier_ids), 4).max(axis=1)
        prune_thresh = max(6.0, 3.0 * float(np.median(marker_max)))
        keep_markers = marker_max <= prune_thresh
        if keep_markers.all() or int(keep_markers.sum()) < 4:
            break
        for i in np.flatnonzero(~keep_markers):
            rejected_ids.append(inlier_ids[i])
        keep_idx = np.flatnonzero(keep_markers)
        inlier_ids = [inlier_ids[i] for i in keep_idx]
        wall_pts = wall_pts.reshape(-1, 4, 2)[keep_idx].reshape(-1, 2)
        cam_pts = cam_pts.reshape(-1, 4, 2)[keep_idx].reshape(-1, 2)
        model = _fit_model(wall_pts, cam_pts, len(inlier_ids))

    mapping: dict[str, Any] = {
        "width": int(pattern["width"]),
        "height": int(pattern["height"]),
        "layout_hash": pattern["layout_hash"],
        "image_shape": [int(gray_u8.shape[0]), int(gray_u8.shape[1])],
        "marker_ids": inlier_ids,
        "rejected_marker_ids": rejected_ids,
        "wall_points": wall_pts.tolist(),
        "camera_points": cam_pts.tolist(),
        "detector_sigma": float(detector_sigma),
        **model,
    }

    reproj = np.linalg.norm(project_points(mapping, wall_pts) - cam_pts, axis=1)
    rms_err = float(np.sqrt(np.mean(reproj**2)))
    max_reproj = float(reproj.max())

    n_markers = len(inlier_ids)
    if n_markers <= 40:
        eval_indices = list(range(n_markers))
    else:
        marker_max = reproj.reshape(n_markers, 4).max(axis=1)
        worst = np.argsort(marker_max)[-24:].tolist()
        even = np.linspace(0, n_markers - 1, 16, dtype=int).tolist()
        eval_indices = sorted(set(worst + even))

    loo_errs: list[float] = []
    for k in eval_indices:
        keep = np.ones(n_markers * 4, dtype=bool)
        keep[k * 4 : k * 4 + 4] = False
        sub_model = _fit_model(wall_pts[keep], cam_pts[keep], n_markers - 1)
        sub_map = {**mapping, **sub_model}
        err = np.linalg.norm(project_points(sub_map, wall_pts[~keep]) - cam_pts[~keep], axis=1)
        loo_errs.extend(err.tolist())

    loo_rms = float(np.sqrt(np.mean(np.square(loo_errs))))
    loo_max = float(max(loo_errs))
    if rms_err > max_error or loo_rms > 1.5 * max_error or loo_max > 4.0 * max_error:
        raise ValueError(
            f"Registration error too large (rms={rms_err:.2f}, max={max_reproj:.2f}, "
            f"loo_rms={loo_rms:.2f}, loo_max={loo_max:.2f}, limit={max_error:.2f})"
        )

    hull = cv2.convexHull(wall_pts.astype(np.float32)).reshape(-1, 2).tolist()
    mapping.update(
        {
            "max_error": max_reproj,
            "rms_error": rms_err,
            "loo_rms_error": loo_rms,
            "loo_max_error": loo_max,
            "hull": hull,
        }
    )
    return mapping


def register_locator(
    locator_rgb: np.ndarray,
    pattern: dict[str, Any],
    black_rgb: np.ndarray | None = None,
    max_error: float = 3.0,
    blur_sigmas: tuple[float, ...] = (0.0, 0.8, 1.5, 2.5, 4.0, 6.0),
) -> dict[str, Any]:
    """Register a camera view of the locator pattern, optionally subtracting a black capture."""
    lum = _to_luminance(locator_rgb)
    if black_rgb is not None:
        black_lum = _to_luminance(black_rgb)
        if black_lum.shape != lum.shape:
            raise EmpressError(f"Black frame shape {black_lum.shape} != locator shape {lum.shape}")
        lum = np.maximum(lum - black_lum, 0.0)

    lo, hi = np.percentile(lum, [1.0, 99.8])
    if hi - lo < 5.0:
        raise EmpressError("Locator image has insufficient contrast for registration")
    gray_u8 = np.clip((lum - lo) * (255.0 / (hi - lo)), 0.0, 255.0).astype(np.uint8)

    valid: list[dict[str, Any]] = []
    errors: list[str] = []
    for sigma in blur_sigmas:
        try:
            valid.append(_register_at_sigma(gray_u8, pattern, max_error=max_error, detector_sigma=sigma))
        except ValueError as exc:
            errors.append(f"sigma={sigma}: {exc}")

    if not valid:
        raise EmpressError("Registration failed across all detector sigmas: " + "; ".join(errors))

    return max(valid, key=lambda m: (len(m["marker_ids"]), -m["loo_rms_error"]))


def render_registration_overlay(
    rgb: np.ndarray,
    mapping: dict[str, Any],
    layout: dict[str, Any],
) -> np.ndarray:
    """Return RGB uint8 diagnostic image showing detected markers, hull, and projected seams."""
    vis = np.clip(rgb, 0, 255).astype(np.uint8).copy()
    if vis.ndim == 2:
        vis = np.stack([vis, vis, vis], axis=-1)

    cam_pts = np.asarray(mapping["camera_points"], dtype=np.float32).reshape(-1, 4, 2)
    for poly in cam_pts:
        cv2.polylines(vis, [np.round(poly).astype(np.int32)], True, (0, 255, 0), 2)

    hull_wall = np.asarray(mapping["hull"], dtype=np.float64)
    hull_cam = project_points(mapping, hull_wall)
    cv2.polylines(vis, [np.round(hull_cam).astype(np.int32)], True, (0, 220, 255), 2)

    for seam in layout["seams"]:
        if seam["axis"] == "v":
            pts = [[seam["pos"], seam["start"]], [seam["pos"], seam["start"] + seam["span"]]]
        else:
            pts = [[seam["start"], seam["pos"]], [seam["start"] + seam["span"], seam["pos"]]]
        if points_in_hull(mapping, pts, perimeter_margin=10.0, perimeter_band=20.0):
            uv = np.round(project_points(mapping, pts)).astype(np.int32)
            cv2.line(vis, tuple(uv[0]), tuple(uv[1]), (255, 160, 0), 2)

    return vis
