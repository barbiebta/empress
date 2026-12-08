"""Unified CLI for supervised checks, dry-runs, and unattended simulated-eye correction."""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import cv2
from PIL import Image

from .broadcaster import serve_forever
from .camera import UVCController, UVCStream, enumerate_avfoundation_video
from .canvas import build_canvas_transport
from .eye_scorer import EyeScorer, bands_to_signed_channels, render_eye_overlay, to_luminance
from .helios import HeliosClient, apply_patch, ensure_hdcp_none, inspect_hdmi_hdcp, save_baseline
from .layout import candidate_layout_from_helios, normalize_layout, verify_inventory
from .patches import get_seam_endpoints, patches_equal, snapshot_seams, zero_patch
from .patterns import generate_pattern_pack
from .registration import register_locator, render_registration_overlay
from .runner import LiveBackend, SyntheticBackend, UnattendedEyeRunner
from .session import EmpressError, Session, atomic_write_json, read_json
from .uniform_meter import (
    DEFAULT_TICKER_TEXT,
    DenseUniformScorer,
    UniformStepper,
    fit_tone_lut,
    measure_vertical_geometry,
    merge_eye_and_geometry,
    render_clean_seam_numbers_overlay,
    render_ticker_frame,
    render_wall_overlay,
)


def _load_image(path: str | Path) -> np.ndarray:
    p = Path(path)
    if p.suffix == ".npz":
        return np.load(p)["mean"]
    raw = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if raw is None:
        return np.asarray(Image.open(p).convert("RGB"), dtype=np.float32)
    if raw.ndim == 2:
        rgb = np.stack([raw, raw, raw], axis=-1)
    elif raw.shape[2] >= 3:
        rgb = cv2.cvtColor(raw[:, :, :3], cv2.COLOR_BGR2RGB)
    else:
        raise EmpressError(f"Unsupported image channels {raw.shape} in {p}")
    arr = rgb.astype(np.float32)
    return (arr / 256.0) if rgb.dtype == np.uint16 else arr


def _save_u16_png(path: Path, rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    u16_bgr = cv2.cvtColor(np.clip(rgb * 256.0, 0, 65535).astype(np.uint16), cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(str(path), u16_bgr):
        raise EmpressError(f"Failed to write 16-bit PNG: {path}")


def _capture_stable(
    stream: UVCStream,
    frames: int,
    max_motion: float,
    attempts: int = 3,
) -> tuple[np.ndarray, dict[str, Any]]:
    last_motion = None
    for _ in range(max(1, attempts)):
        rgb, meta = stream.capture(frames)
        mot = meta.get("motion_max_fraction")
        if mot is None or float(mot) <= max_motion:
            return rgb, meta
        last_motion = float(mot)
        time.sleep(0.3)
    raise EmpressError(
        f"Camera capture exceeded motion limit ({last_motion:.4f} > {max_motion:.4f}) after {attempts} attempts"
    )


def _emit(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True), flush=True)


def _require_live(args: argparse.Namespace) -> None:
    if not getattr(args, "live", False):
        raise EmpressError("This hardware command requires explicit --live")


def cmd_discover(args: argparse.Namespace) -> None:
    _require_live(args)
    cfg = read_json(args.config)
    with HeliosClient.from_config(cfg) as client:
        state = client.get_state()
        hdcp = ensure_hdcp_none(client) if args.set_hdcp_none else inspect_hdmi_hdcp(state)
    atomic_write_json(args.output, state)
    out: dict[str, Any] = {
        "state_saved": str(args.output),
        "receivers": len(state.get("dev", {}).get("receivers", {})),
        "hdmi_hdcp": hdcp,
        "display": state.get("dev", {}).get("display", {}),
    }
    if args.candidate_layout:
        layout = candidate_layout_from_helios(state)
        atomic_write_json(args.candidate_layout, layout)
        out["candidate_layout"] = str(args.candidate_layout)
        out["wall_dimensions"] = f"{layout['width']}x{layout['height']}"
        out["seams"] = len(layout["seams"])
        out["ordering_verified"] = layout["ordering_verified"]
    _emit(out)


def cmd_check_camera(args: argparse.Namespace) -> None:
    _require_live(args)
    cfg = read_json(args.config)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    devices = enumerate_avfoundation_video(cfg["camera"].get("ffmpeg", "ffmpeg"))
    uvc = UVCController(
        device_name=cfg["camera"].get("device_name", "4K UVC Camera"),
        uvc_util_path=cfg["camera"].get("uvc_util"),
    )
    with UVCStream(cfg["camera"], mode="rgb", log_path=out_dir / "camera.log") as stream:
        rgb, meta = stream.capture(args.frames)
    preview = out_dir / "preview.png"
    Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).save(preview)
    np.savez_compressed(out_dir / "mean.npz", mean=rgb)
    _emit(
        {
            "avfoundation_video_devices": devices,
            "preview": str(preview),
            "shape": list(rgb.shape),
            "mean_rgb": rgb.mean(axis=(0, 1)).tolist(),
            "acquisition": meta,
            "uvc_controls": uvc.snapshot(),
        }
    )


def cmd_make_patterns(args: argparse.Namespace) -> None:
    layout = normalize_layout(read_json(args.layout))
    meta = generate_pattern_pack(
        layout,
        args.output_dir,
        cell_px=args.cell_px,
        step=args.step,
        level=args.level,
    )
    _emit(
        {
            "output_dir": str(args.output_dir),
            "width": meta["width"],
            "height": meta["height"],
            "marker_count": len(meta["markers"]),
            "marker_size": meta["marker_size"],
            "step": meta["step"],
            "layout_hash": meta["layout_hash"],
        }
    )


def cmd_show(args: argparse.Namespace) -> None:
    _require_live(args)
    cfg = read_json(args.config)
    if cfg["canvas"].get("mode") == "still":
        with HeliosClient.from_config(cfg) as client:
            res = build_canvas_transport(cfg, helios_client=client).show(args.image)
    else:
        res = build_canvas_transport(cfg).show(args.image)
    _emit(res)


def cmd_register(args: argparse.Namespace) -> None:
    pattern = read_json(args.pattern_json)
    loc_rgb = _load_image(args.locator_image)
    black_rgb = _load_image(args.black_image) if args.black_image else None
    mapping = register_locator(loc_rgb, pattern, black_rgb=black_rgb, max_error=args.max_error)
    atomic_write_json(args.output, mapping)
    if args.overlay and args.layout:
        layout = normalize_layout(read_json(args.layout))
        vis = render_registration_overlay(loc_rgb, mapping, layout)
        Path(args.overlay).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(vis).save(args.overlay)
    _emit(
        {
            "output": str(args.output),
            "kind": mapping["kind"],
            "markers": len(mapping["marker_ids"]),
            "rejected_markers": len(mapping["rejected_marker_ids"]),
            "max_error": mapping["max_error"],
            "loo_max_error": mapping["loo_max_error"],
        }
    )


def cmd_measure_eye(args: argparse.Namespace) -> None:
    layout = normalize_layout(read_json(args.layout))
    mapping = read_json(args.map)
    rgb = _load_image(args.image)
    black_rgb = _load_image(args.black_image) if args.black_image else None
    scorer = EyeScorer(mapping, layout)
    score_res = scorer.score(rgb, black_rgb=black_rgb)
    err, valid, defs = bands_to_signed_channels(score_res, layout)
    out = {
        **score_res,
        "signed_channels": err.tolist(),
        "valid_channels": valid.tolist(),
        "channels": defs,
    }
    atomic_write_json(args.output, out)
    if args.overlay:
        vis = render_eye_overlay(rgb, mapping, layout, score_res)
        Path(args.overlay).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(vis).save(args.overlay)
    _emit(
        {
            "output": str(args.output),
            "covered_seams": len(score_res["covered_seam_ids"]),
            "uncovered_seams": len(score_res["uncovered_seam_ids"]),
            "valid_seams": len(score_res["valid_seam_ids"]),
            "body_rms": score_res["body_rms"],
            "endpoint_rms": score_res["endpoint_rms"],
            "all_rms": score_res["all_rms"],
        }
    )


def _run_runner(args: argparse.Namespace, dry_run: bool) -> None:
    if not args.live and not args.synthetic:
        raise EmpressError("Specify either --live or --synthetic")
    if args.live and args.synthetic:
        raise EmpressError("Choose only one of --live or --synthetic")
    cfg = read_json(args.config)
    layout = normalize_layout(read_json(args.layout))
    session = Session(args.session)
    anchor_patch = read_json(args.anchor_patch) if getattr(args, "anchor_patch", None) else None
    exclude_seam_ids: set[str] = set()
    for p in getattr(args, "exclude_seams_from", []) or []:
        data = read_json(p)
        exclude_seam_ids.update(str(s) for s in (data.get("solved_seams") or data.get("covered_seams") or []))

    backend = LiveBackend(cfg, session) if args.live else SyntheticBackend(layout)
    try:
        runner = UnattendedEyeRunner(
            session=session,
            config=cfg,
            layout=layout,
            backend=backend,
            live=bool(args.live),
            dry_run=dry_run,
            anchor_patch=anchor_patch,
            exclude_seam_ids=exclude_seam_ids,
        )
        res = runner.run(passes=getattr(args, "passes", None), resume=getattr(args, "resume", False))
        _emit(res)
    finally:
        backend.close()


def cmd_dry_run(args: argparse.Namespace) -> None:
    _run_runner(args, dry_run=True)


def cmd_run_eye(args: argparse.Namespace) -> None:
    _run_runner(args, dry_run=False)


def cmd_baseline(args: argparse.Namespace) -> None:
    _require_live(args)
    cfg = read_json(args.config)
    layout = normalize_layout(read_json(args.layout))
    session = Session(args.session)
    with HeliosClient.from_config(cfg) as client:
        patch = save_baseline(session, client, layout)
    _emit({"baseline": str(session.path("baseline.json")), "receivers": len(patch["dev"]["receivers"])})


def cmd_apply(args: argparse.Namespace) -> None:
    _require_live(args)
    cfg = read_json(args.config)
    layout = normalize_layout(read_json(args.layout))
    session = Session(args.session)
    patch = read_json(args.patch)
    with HeliosClient.from_config(cfg) as client:
        applied = apply_patch(
            session,
            client,
            layout,
            patch,
            endpoint_bound=float(cfg["control"].get("endpoint_bound", 0.15)),
            live=True,
            settle_seconds=float(cfg["control"].get("settle_seconds", 0.6)),
        )
    _emit({"applied": True, "receivers": len(applied["dev"]["receivers"])})


def cmd_restore_baseline(args: argparse.Namespace) -> None:
    _require_live(args)
    cfg = read_json(args.config)
    layout = normalize_layout(read_json(args.layout))
    session = Session(args.session)
    baseline = read_json(session.path("baseline.json"))
    with HeliosClient.from_config(cfg) as client:
        apply_patch(
            session,
            client,
            layout,
            baseline,
            endpoint_bound=float(cfg["control"].get("endpoint_bound", 0.15)),
            live=True,
            settle_seconds=float(cfg["control"].get("settle_seconds", 0.6)),
        )
    _emit({"restored_baseline": str(session.path("baseline.json"))})


def cmd_serve_canvas(args: argparse.Namespace) -> None:
    token = os.environ.get(args.token_env)
    allow_renderers = args.allow_renderer or ["192.168.0.3"]
    serve_forever(
        bind=args.bind,
        port=args.port,
        token=token,
        allow_renderers=allow_renderers,
        allow_controllers=args.allow_controller,
    )


def cmd_ptz(args: argparse.Namespace) -> None:
    _require_live(args)
    cfg = read_json(args.config)
    cam_cfg = cfg["camera"]
    uvc = UVCController(
        device_name=cam_cfg.get("device_name", "4K UVC Camera"),
        uvc_util_path=cam_cfg.get("uvc_util"),
    )
    if args.pan is not None or args.tilt is not None:
        cur_pt = uvc.get("pan-tilt-abs")
        import re

        parsed = {k: int(v) for k, v in re.findall(r"(pan|tilt)=(-?\d+)", cur_pt)}
        if "pan" not in parsed or "tilt" not in parsed:
            raise EmpressError(f"Unable to parse current pan-tilt-abs: {cur_pt!r}")
        pan = int(args.pan) if args.pan is not None else parsed["pan"]
        tilt = int(args.tilt) if args.tilt is not None else parsed["tilt"]
        uvc.set("pan-tilt-abs", f"{{pan={pan},tilt={tilt}}}", settle_seconds=2.5)
    if args.zoom is not None:
        uvc.set("zoom-abs", int(args.zoom), settle_seconds=4.0)
    if args.auto_focus is not None:
        uvc.set("auto-focus", args.auto_focus.lower(), settle_seconds=0.5)
    if args.focus is not None:
        uvc.set("auto-focus", "false", settle_seconds=0.3)
        uvc.set("focus-abs", int(args.focus), settle_seconds=1.5)
    if args.auto_exposure is not None:
        uvc.set("auto-exposure-mode", int(args.auto_exposure), settle_seconds=0.3)
    if args.exposure is not None:
        uvc.set("exposure-time-abs", int(args.exposure), settle_seconds=0.5)
    for item in args.set_control:
        if "=" not in item:
            raise EmpressError(f"--set expects key=value, got {item!r}")
        k, v = item.split("=", 1)
        uvc.set(k, v, settle_seconds=0.5)
    _emit(uvc.snapshot())


def cmd_probe_ldm(args: argparse.Namespace) -> None:
    _require_live(args)
    if args.side not in ("l", "r", "t", "b"):
        raise EmpressError("--side must be l, r, t, or b")
    cfg = read_json(args.config)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with HeliosClient.from_config(cfg) as client:
        before_state = client.get_state()
        before = snapshot_seams(before_state)
        receivers = before["dev"]["receivers"]
        if args.receiver not in receivers:
            raise EmpressError(f"Unknown receiver {args.receiver!r}")
        ldms = receivers[args.receiver]["ldms"]
        if args.ldm not in ldms:
            raise EmpressError(f"Unknown LDM {args.ldm!r} on receiver {args.receiver}")

        probe = copy.deepcopy(before)
        cur_val = float(probe["dev"]["receivers"][args.receiver]["ldms"][args.ldm]["seams"][args.side])
        probe["dev"]["receivers"][args.receiver]["ldms"][args.ldm]["seams"][args.side] = round(cur_val + args.delta, 5)
        try:
            client.set_state(probe)
            client.set_state({"dev": {"display": {"seamsShow": "default"}}})
            time.sleep(args.hold)
            with UVCStream(cfg["camera"], mode="rgb", log_path=out_dir / "camera.log") as stream:
                rgb, meta = stream.capture(10)
            tag = args.receiver.replace(":", "")[-6:]
            preview_path = out_dir / f"probe-{tag}-m{args.ldm}-{args.side}.png"
            Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).save(preview_path)
        finally:
            client.set_state(before)
            time.sleep(0.3)
            restored = snapshot_seams(client.get_state())
            if not patches_equal(restored, before):
                raise EmpressError("Failed to restore HELIOS seams after probe-ldm!")
    _emit(
        {
            "preview": str(preview_path),
            "receiver": args.receiver,
            "ldm": args.ldm,
            "side": args.side,
            "delta": args.delta,
            "restored": True,
            "acquisition": meta,
        }
    )


def _parse_region(spec: str | None) -> tuple[float, float, float, float] | None:
    if not spec:
        return None
    parts = [float(x.strip()) for x in spec.split(",")]
    if len(parts) != 4:
        raise EmpressError(f"--region expects x0,y0,x1,y1, got {spec!r}")
    return (parts[0], parts[1], parts[2], parts[3])


def cmd_fit_tone_lut(args: argparse.Namespace) -> None:
    samples: list[tuple[int, float]] = []
    for item in args.sample:
        if ":" not in item:
            raise EmpressError(f"--sample expects GRAY_LEVEL:IMAGE_PATH, got {item!r}")
        level_str, img_path = item.split(":", 1)
        lum = to_luminance(_load_image(img_path))
        h, w = lum.shape
        crop = lum[int(0.2 * h) : int(0.8 * h), int(0.2 * w) : int(0.8 * w)]
        samples.append((int(level_str), float(crop.mean())))
    lut = fit_tone_lut(samples, gamma=float(args.gamma))
    atomic_write_json(args.output, lut)
    _emit({"output": str(args.output), **lut})


def cmd_inspect_seams(args: argparse.Namespace) -> None:
    layout = normalize_layout(read_json(args.layout))
    region = _parse_region(args.region)
    tone_lut = read_json(args.tone_lut) if args.tone_lut else None
    ticker_text = None if args.no_ticker else args.ticker

    if args.live:
        if not args.config or not args.session:
            raise EmpressError("Live inspect-seams requires --config and --session")
        cfg = read_json(args.config)
        session = Session(args.session)
        out_dir = session.path("inspect")
        out_dir.mkdir(parents=True, exist_ok=True)
        settle_s = max(float(cfg["control"].get("settle_seconds", 0.6)), 1.2)
        max_motion = max(float(cfg["camera"].get("motion_max_fraction", 0.01)), 0.01)
        frames = int(cfg["control"].get("capture_frames", 20))
        uvc = UVCController(cfg["camera"].get("device_name", "4K UVC Camera"), cfg["camera"].get("uvc_util"))
        base_focus = int(args.defocus_abs) if args.defocus_abs is not None else int(uvc.get("focus-abs"))

        with HeliosClient.from_config(cfg) as client:
            canvas = build_canvas_transport(cfg, helios_client=client)
            with UVCStream(cfg["camera"], log_path=out_dir / "camera.log") as stream:
                # Hide overlays strictly during measurement: show black -> locator -> gray pattern
                black_p = args.black_pattern or str(session.path("patterns", "black.png"))
                loc_p = args.locator_pattern or str(session.path("patterns", "locator.png"))
                gray_p = args.gray_pattern or str(session.path("patterns", "gray160.png"))
                pat_json = read_json(args.pattern_json or str(session.path("patterns", "locator.json")))

                uvc.set("auto-focus", "false", settle_seconds=0.2)
                uvc.set("focus-abs", base_focus, settle_seconds=0.8)
                canvas.show(black_p)
                time.sleep(settle_s)
                black_rgb, black_meta = _capture_stable(stream, frames, max_motion)
                if float(black_rgb.mean()) > 25.0:
                    raise EmpressError(
                        f"Black capture mean too bright ({black_rgb.mean():.1f}); check canvas settle / ambient light"
                    )
                _save_u16_png(out_dir / "black.png", black_rgb)

                loc_meta = None
                if args.map:
                    mapping = read_json(args.map)
                else:
                    canvas.show(loc_p)
                    time.sleep(settle_s)
                    loc_rgb, loc_meta = _capture_stable(stream, frames, max_motion)
                    _save_u16_png(out_dir / "locator.png", loc_rgb)
                    mapping = register_locator(loc_rgb, pat_json, black_rgb=black_rgb)
                    atomic_write_json(out_dir / "map.json", mapping)

                canvas.show(gray_p)
                time.sleep(settle_s)
                rgb, gray_meta = _capture_stable(stream, frames, max_motion)
                if float(rgb.mean()) < 25.0:
                    raise EmpressError(
                        f"Gray capture mean too dark ({rgb.mean():.1f}); check HELIOS HDMI input and HDCP"
                    )
                _save_u16_png(out_dir / "gray_defocus.png", rgb)
                Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).save(out_dir / "gray_preview.png")

                sharp_rgb = None
                sharp_map = None
                sharp_meta = None
                if args.sharp_focus_abs is not None:
                    uvc.set("focus-abs", int(args.sharp_focus_abs), settle_seconds=0.8)
                    sharp_rgb, sharp_meta = _capture_stable(stream, frames, max_motion)
                    sharp_map = mapping
                    _save_u16_png(out_dir / "gray_sharp.png", sharp_rgb)
                    uvc.set("focus-abs", base_focus, settle_seconds=0.8)

                atomic_write_json(
                    out_dir / "capture-meta.json",
                    {
                        "focus_defocus": base_focus,
                        "focus_sharp": int(args.sharp_focus_abs) if args.sharp_focus_abs is not None else None,
                        "black_mean": float(black_rgb.mean()),
                        "gray_mean": float(rgb.mean()),
                        "sharp_mean": float(sharp_rgb.mean()) if sharp_rgb is not None else None,
                        "motion_max": {
                            "black": black_meta.get("motion_max_fraction"),
                            "locator": loc_meta.get("motion_max_fraction") if loc_meta else None,
                            "gray_defocus": gray_meta.get("motion_max_fraction"),
                            "gray_sharp": sharp_meta.get("motion_max_fraction") if sharp_meta else None,
                        },
                    },
                )
    else:
        if not args.image or not args.map:
            raise EmpressError("Offline inspect-seams requires --image and --map (or pass --live)")
        rgb = _load_image(args.image)
        mapping = read_json(args.map)
        black_rgb = _load_image(args.black_image) if args.black_image else None
        sharp_rgb = _load_image(args.sharp_image) if args.sharp_image else None
        sharp_map = read_json(args.sharp_map) if args.sharp_map else (mapping if sharp_rgb is not None else None)

    scorer = DenseUniformScorer(
        mapping,
        layout,
        core_half=float(args.core_half),
        flank_lo=float(args.flank_lo),
        flank_hi=float(args.flank_hi),
        blur_sigma_wall=float(args.blur_sigma),
        region=region,
    )
    eye_res = scorer.score(
        rgb,
        black_rgb=black_rgb,
        tone_lut=tone_lut,
        target_contrast=float(args.target_contrast),
        deadband=float(args.deadband),
    )
    geo_res = (
        measure_vertical_geometry(sharp_rgb, sharp_map, layout, region=region)
        if (sharp_rgb is not None and sharp_map is not None)
        else None
    )
    inspection = merge_eye_and_geometry(eye_res, geo_res)
    if args.output_json:
        atomic_write_json(args.output_json, inspection)

    overlay_path = Path(args.wall_overlay) if args.wall_overlay else None
    if overlay_path or args.show_overlay:
        overlay_img = render_wall_overlay(
            layout,
            inspection,
            bg_level=int(args.bg_level),
            single_seam_id=args.seam,
            ticker_text=ticker_text,
        )
        if overlay_path is None:
            overlay_path = Path(args.session or ".") / "inspect" / "wall-overlay.png"
        overlay_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(overlay_img).save(overlay_path)
        if args.show_overlay:
            _require_live(args)
            cfg = read_json(args.config)
            with HeliosClient.from_config(cfg) as client:
                build_canvas_transport(cfg, helios_client=client).show(overlay_path)

    if args.examine_overlay:
        exam_img = render_clean_seam_numbers_overlay(layout, inspection, bg_level=160, text_level=184, font_size=10)
        ex_path = Path(args.examine_overlay)
        ex_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(exam_img).save(ex_path)

    counts = {"too_bright": 0, "too_dark": 0, "flat": 0}
    for rec in inspection["seams"].values():
        if rec.get("valid") and rec.get("verdict") in counts:
            counts[rec["verdict"]] += 1
    _emit(
        {
            "output_json": str(args.output_json) if args.output_json else None,
            "wall_overlay": str(overlay_path) if overlay_path else None,
            "examine_overlay": str(args.examine_overlay) if args.examine_overlay else None,
            "covered_count": inspection["covered_count"],
            "valid_count": inspection["valid_count"],
            "eye_rms": inspection["eye_rms"],
            "verdicts": counts,
            "geometry_summary": inspection["geometry_summary"],
        }
    )


def cmd_show_overlay(args: argparse.Namespace) -> None:
    _require_live(args)
    cfg = read_json(args.config)
    base_rgb = np.clip(_load_image(args.image), 0, 255).astype(np.uint8)
    tmp_dir = Path(args.image).parent
    tmp_frame = tmp_dir / ".live-ticker-frame.png"
    tmp_stage = tmp_dir / ".live-ticker-frame.tmp.png"
    with HeliosClient.from_config(cfg) as client:
        canvas = build_canvas_transport(cfg, helios_client=client)
        if args.no_ticker:
            canvas.show(args.image)
            _emit({"displayed": str(args.image), "animated": False})
            return
        started = time.monotonic()
        offset = 0
        interval = 1.0 / max(float(args.fps), 0.5)
        frames_sent = 0
        try:
            while True:
                frame = render_ticker_frame(base_rgb, ticker_text=args.ticker, offset_px=offset)
                Image.fromarray(frame).save(tmp_stage, format="PNG", compress_level=1)
                os.replace(tmp_stage, tmp_frame)
                canvas.show(tmp_frame)
                frames_sent += 1
                offset += int(args.speed_px)
                if args.seconds > 0 and (time.monotonic() - started) >= float(args.seconds):
                    break
                time.sleep(interval)
        except KeyboardInterrupt:
            pass
    _emit({"displayed": str(args.image), "animated": True, "frames_sent": frames_sent})


def cmd_step_uniform(args: argparse.Namespace) -> None:
    layout = normalize_layout(read_json(args.layout))
    inspection = read_json(args.inspection)
    current_patch = read_json(args.current_patch)
    state = read_json(args.state_json) if (args.state_json and Path(args.state_json).exists()) else None
    next_state, next_patch, rows = UniformStepper.propose_step(
        state,
        inspection,
        current_patch,
        layout,
        initial_step=float(args.initial_step),
        min_step=float(args.min_step),
        bound=float(args.bound),
    )
    atomic_write_json(args.output_patch, next_patch)
    if args.state_json:
        atomic_write_json(args.state_json, next_state)

    if args.print_table:
        print(f"pass={next_state['pass_index']} active_seams={len(rows)}", flush=True)
        print(f"{'seam':>5s} {'ax':>2s} {'eye%':>7s} {'geo%':>7s} {'agr':>8s} {'verdict':>10s} {'old':>7s} {'new':>7s} {'delta':>7s} {'step':>7s}  note")
        for r in rows:
            gs = f"{r['geo_pct']:+6.1f}%" if r["geo_pct"] is not None else "    n/a"
            print(
                f"{r['seam_id']:>5s} {r['axis']:>2s} {r['eye_pct']:+6.2f}% {gs:>7s} {r['agreement']:>8s} "
                f"{r['verdict']:>10s} {r['old']:+7.4f} {r['new']:+7.4f} {r['delta']:+7.4f} {r['step_size']:7.5f}  {r['note']}"
            )

    applied = False
    if args.apply:
        _require_live(args)
        if not args.config or not args.session:
            raise EmpressError("--apply requires --config, --session, and --live")
        cfg = read_json(args.config)
        session = Session(args.session)
        with HeliosClient.from_config(cfg) as client:
            apply_patch(
                session,
                client,
                layout,
                next_patch,
                endpoint_bound=float(args.bound),
                live=True,
                settle_seconds=float(cfg["control"].get("settle_seconds", 0.6)),
            )
        applied = True

    _emit(
        {
            "pass_index": next_state["pass_index"],
            "seams_stepped": sum(1 for r in rows if abs(r["delta"]) > 1e-7),
            "seams_held": sum(1 for r in rows if abs(r["delta"]) <= 1e-7),
            "output_patch": str(args.output_patch),
            "applied": applied,
        }
    )


def cmd_converge_uniform(args: argparse.Namespace) -> None:
    """Single-stream low-jitter calibration & uniform sign-flip convergence to flat + examine overlay."""
    _require_live(args)
    cfg = read_json(args.config)
    session = Session(args.session)
    layout = normalize_layout(read_json(args.layout))
    mapping = read_json(args.map)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pat_dir = Path(args.patterns_dir)
    max_motion = max(float(cfg["camera"].get("motion_max_fraction", 0.01)), 0.01)

    uvc = UVCController(cfg["camera"].get("device_name", "4K UVC Camera"), cfg["camera"].get("uvc_util"))
    if int(args.min_zoom) > 0 and int(uvc.get("zoom-abs")) < int(args.min_zoom):
        raise EmpressError(f"Camera zoom-abs={uvc.get('zoom-abs')} < min_zoom={args.min_zoom}; aim camera first")
    if str(uvc.get("auto-focus")).lower() != "false":
        uvc.set("auto-focus", "false", settle_seconds=0.2)
    if int(uvc.get("focus-abs")) != int(args.focus_abs):
        uvc.set("focus-abs", int(args.focus_abs), settle_seconds=0.8)
    if int(uvc.get("exposure-time-abs")) != int(args.exposure):
        uvc.set("exposure-time-abs", int(args.exposure), settle_seconds=0.3)
    if int(uvc.get("iris-abs")) != int(args.iris):
        uvc.set("iris-abs", int(args.iris), settle_seconds=0.3)

    with HeliosClient.from_config(cfg) as client:
        ensure_hdcp_none(client)
        st = client.get_state()
        if st.get("dev", {}).get("ingest", {}).get("input") != "hdmi":
            client.set_state({"dev": {"ingest": {"input": "hdmi"}}})
            st = client.get_state()
        canvas = build_canvas_transport(cfg, helios_client=client)

        cur_patch = snapshot_seams(st)
        if args.clear_first:
            zp = zero_patch(cur_patch)
            if not patches_equal(cur_patch, zp):
                cur_patch = apply_patch(
                    session,
                    client,
                    layout,
                    zp,
                    endpoint_bound=float(args.bound),
                    live=True,
                    settle_seconds=float(cfg["control"].get("settle_seconds", 0.6)),
                )
        atomic_write_json(out_dir / "pass0-patch.json", cur_patch)

        with UVCStream(cfg["camera"], log_path=out_dir / "camera.log") as stream:
            if args.black_image and Path(args.black_image).exists():
                black_rgb = _load_image(args.black_image)
            else:
                canvas.show(pat_dir / "black.png")
                time.sleep(float(args.settle_seconds))
                black_rgb, _ = _capture_stable(stream, min(int(args.frames), 60), max_motion)
                if float(black_rgb.mean()) > 25.0:
                    raise EmpressError(f"Black capture mean too bright ({black_rgb.mean():.1f})")
                _save_u16_png(out_dir / "black.png", black_rgb)

            if args.tone_lut and Path(args.tone_lut).exists():
                tone_lut = read_json(args.tone_lut)
            else:
                h, w = black_rgb.shape[:2]
                blk_lum = float(to_luminance(black_rgb)[int(0.2 * h) : int(0.8 * h), int(0.2 * w) : int(0.8 * w)].mean())
                samples: list[tuple[int, float]] = [(0, blk_lum)]
                for lvl, fname in [(64, "gray64.png"), (112, "gray112.png"), (160, "gray160.png"), (208, "gray208.png"), (240, "gray240.png")]:
                    p = pat_dir / fname
                    if not p.exists():
                        continue
                    canvas.show(p)
                    time.sleep(1.0)
                    if int(args.discard_frames) > 0:
                        stream.capture(min(int(args.discard_frames), 15))
                    g_rgb, _ = _capture_stable(stream, 20, max_motion)
                    g_lum = float(to_luminance(g_rgb)[int(0.2 * h) : int(0.8 * h), int(0.2 * w) : int(0.8 * w)].mean())
                    if float(g_rgb.max()) < 252.0:
                        samples.append((lvl, g_lum))
                tone_lut = fit_tone_lut(samples, gamma=2.2)
                atomic_write_json(out_dir / "tone-lut.json", tone_lut)

            scorer = DenseUniformScorer(mapping, layout)
            gray_pat = pat_dir / "gray160.png"

            def _capture_gray() -> np.ndarray:
                canvas.show(gray_pat)
                time.sleep(float(args.settle_seconds))
                if int(args.discard_frames) > 0:
                    stream.capture(int(args.discard_frames))
                rgb, _ = _capture_stable(stream, int(args.frames), max_motion)
                return rgb

            rgb0a = _capture_gray()
            rgb0b, _ = _capture_stable(stream, int(args.frames), max_motion)
            insp0a = scorer.score(rgb0a, black_rgb=black_rgb, tone_lut=tone_lut, target_contrast=float(args.target_contrast), deadband=float(args.deadband))
            insp0b = scorer.score(rgb0b, black_rgb=black_rgb, tone_lut=tone_lut, target_contrast=float(args.target_contrast), deadband=float(args.deadband))
            diffs = [
                abs(float(insp0a["seams"][sid]["contrast"]) - float(insp0b["seams"][sid]["contrast"]))
                for sid, r in insp0b["seams"].items()
                if r.get("valid")
            ]
            rep_mean = float(np.mean(diffs)) if diffs else 0.0
            rep_max = float(np.max(diffs)) if diffs else 0.0
            if rep_mean > float(args.max_repeat_diff):
                raise EmpressError(
                    f"Repeatability check failed: mean_abs_diff={rep_mean * 100.0:.4f}% > {float(args.max_repeat_diff) * 100.0:.4f}%"
                )

            insp = insp0b
            final_rgb = rgb0b
            atomic_write_json(out_dir / "pass0-inspection.json", insp)
            step_state = None
            final_pass = 0
            for k in range(1, int(args.max_passes) + 1):
                step_state, next_patch, rows = UniformStepper.propose_step(
                    step_state,
                    insp,
                    cur_patch,
                    layout,
                    initial_step=float(args.initial_step),
                    min_step=float(args.min_step),
                    bound=float(args.bound),
                )
                stepped = sum(1 for r in rows if abs(r["delta"]) > 1e-7)
                if stepped == 0:
                    break
                cur_patch = apply_patch(
                    session,
                    client,
                    layout,
                    next_patch,
                    endpoint_bound=float(args.bound),
                    live=True,
                    settle_seconds=float(cfg["control"].get("settle_seconds", 0.6)),
                )
                atomic_write_json(out_dir / f"pass{k}-patch.json", cur_patch)
                atomic_write_json(out_dir / "stepper-state.json", step_state)

                final_rgb = _capture_gray()
                insp = scorer.score(
                    final_rgb,
                    black_rgb=black_rgb,
                    tone_lut=tone_lut,
                    target_contrast=float(args.target_contrast),
                    deadband=float(args.deadband),
                )
                atomic_write_json(out_dir / f"pass{k}-inspection.json", insp)
                final_pass = k

                if float(args.overlay_pop_seconds) > 0:
                    ov = render_wall_overlay(layout, insp, bg_level=140, ticker_text=None)
                    ov_p = out_dir / f"pass{k}-color-overlay.png"
                    Image.fromarray(ov).save(ov_p)
                    canvas.show(ov_p)
                    time.sleep(float(args.overlay_pop_seconds))

                valid_rows = [r for r in insp["seams"].values() if r.get("valid")]
                if all(r["verdict"] == "flat" for r in valid_rows):
                    break

        _save_u16_png(out_dir / "final-gray.png", final_rgb)
        Image.fromarray(np.clip(final_rgb, 0, 255).astype(np.uint8)).save(out_dir / "final-gray-preview.png")
        exam_img = render_clean_seam_numbers_overlay(
            layout, insp, bg_level=int(args.examine_bg), text_level=int(args.examine_text), font_size=10
        )
        exam_path = out_dir / "final-examine-overlay.png"
        Image.fromarray(exam_img).save(exam_path)
        canvas.show(exam_path)

    smap = {s["id"]: s for s in layout["seams"]}
    valid = [r for r in insp["seams"].values() if r.get("valid")]
    h_vals = [get_seam_endpoints(cur_patch, smap[r["seam_id"]])[0][0] for r in valid]
    _emit(
        {
            "final_pass": final_pass,
            "repeatability_mean_diff": rep_mean,
            "repeatability_max_diff": rep_max,
            "valid_count": insp["valid_count"],
            "eye_rms": insp["eye_rms"],
            "flat": sum(1 for r in valid if r["verdict"] == "flat"),
            "too_bright": sum(1 for r in valid if r["verdict"] == "too_bright"),
            "too_dark": sum(1 for r in valid if r["verdict"] == "too_dark"),
            "helios_range": [float(min(h_vals)), float(max(h_vals))] if h_vals else None,
            "examine_overlay": str(exam_path),
        }
    )


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="empress", description="Empress LED wall seam correction CLI")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("discover", help="Read HELIOS inventory and optionally check/set HDCP=none")
    p.add_argument("--config", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--candidate-layout")
    p.add_argument("--set-hdcp-none", action="store_true")
    p.add_argument("--live", action="store_true")
    p.set_defaults(func=cmd_discover)

    p = sub.add_parser("check-camera", help="Capture preview frame and inspect USB camera controls")
    p.add_argument("--config", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--frames", type=int, default=15)
    p.add_argument("--live", action="store_true")
    p.set_defaults(func=cmd_check_camera)

    p = sub.add_parser("make-patterns", help="Generate native-resolution ArUco locator and measurement PNGs")
    p.add_argument("--layout", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--cell-px", type=int, default=3)
    p.add_argument("--step", type=int, default=None)
    p.add_argument("--level", type=int, default=160)
    p.set_defaults(func=cmd_make_patterns)

    p = sub.add_parser("show", help="Display a PNG on the wall via RemoteCanvas or StillStore")
    p.add_argument("--config", required=True)
    p.add_argument("--image", required=True)
    p.add_argument("--live", action="store_true")
    p.set_defaults(func=cmd_show)

    p = sub.add_parser("register", help="Register locator capture and emit wall-to-camera mapping")
    p.add_argument("--locator-image", required=True)
    p.add_argument("--pattern-json", required=True)
    p.add_argument("--black-image")
    p.add_argument("--layout")
    p.add_argument("--max-error", type=float, default=3.0)
    p.add_argument("--output", required=True)
    p.add_argument("--overlay")
    p.set_defaults(func=cmd_register)

    p = sub.add_parser("measure-eye", help="Measure simulated-eye signed seam contrasts on a captured image")
    p.add_argument("--image", required=True)
    p.add_argument("--map", required=True)
    p.add_argument("--layout", required=True)
    p.add_argument("--black-image")
    p.add_argument("--output", required=True)
    p.add_argument("--overlay")
    p.set_defaults(func=cmd_measure_eye)

    p = sub.add_parser("dry-run", help="Register + measure simulated eye + preview step with zero HELIOS writes")
    p.add_argument("--session", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--layout", required=True)
    p.add_argument("--anchor-patch")
    p.add_argument("--live", action="store_true")
    p.add_argument("--synthetic", action="store_true")
    p.set_defaults(func=cmd_dry_run)

    p = sub.add_parser("run-eye", help="Run unattended closed-loop simulated-eye correction")
    p.add_argument("--session", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--layout", required=True)
    p.add_argument("--anchor-patch")
    p.add_argument("--exclude-seams-from", action="append", default=[])
    p.add_argument("--passes", type=int, default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--live", action="store_true")
    p.add_argument("--synthetic", action="store_true")
    p.set_defaults(func=cmd_run_eye)

    p = sub.add_parser("baseline", help="Save immutable HELIOS arrival baseline for a session")
    p.add_argument("--session", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--layout", required=True)
    p.add_argument("--live", action="store_true")
    p.set_defaults(func=cmd_baseline)

    p = sub.add_parser("apply", help="Apply a validated seam patch to HELIOS with readback verification")
    p.add_argument("--session", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--layout", required=True)
    p.add_argument("--patch", required=True)
    p.add_argument("--live", action="store_true")
    p.set_defaults(func=cmd_apply)

    p = sub.add_parser("restore-baseline", help="Restore the session baseline seam patch to HELIOS")
    p.add_argument("--session", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--layout", required=True)
    p.add_argument("--live", action="store_true")
    p.set_defaults(func=cmd_restore_baseline)

    p = sub.add_parser(
        "serve-canvas",
        help="Host HDMI pattern broadcaster on this Mac for the Windows browser (e.g. 192.168.0.3)",
    )
    p.add_argument("--bind", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8770)
    p.add_argument(
        "--allow-renderer",
        action="append",
        default=[],
        help="Allowlisted Windows browser IP (default 192.168.0.3; repeatable)",
    )
    p.add_argument("--allow-controller", action="append", default=[])
    p.add_argument("--token-env", default="EMPRESS_CANVAS_TOKEN")
    p.set_defaults(func=cmd_serve_canvas)

    p = sub.add_parser("ptz", help="Inspect or adjust Tenveo USB UVC controls (pan/tilt/zoom/focus/exposure)")
    p.add_argument("--config", required=True)
    p.add_argument("--pan", type=int, default=None)
    p.add_argument("--tilt", type=int, default=None)
    p.add_argument("--zoom", type=int, default=None)
    p.add_argument("--focus", type=int, default=None)
    p.add_argument("--auto-focus", default=None)
    p.add_argument("--exposure", type=int, default=None)
    p.add_argument("--auto-exposure", type=int, default=None)
    p.add_argument("--set", dest="set_control", action="append", default=[])
    p.add_argument("--live", action="store_true")
    p.set_defaults(func=cmd_ptz)

    p = sub.add_parser("probe-ldm", help="Temporarily pulse one LDM seam edge, capture preview, and restore")
    p.add_argument("--config", required=True)
    p.add_argument("--receiver", required=True)
    p.add_argument("--ldm", required=True)
    p.add_argument("--side", required=True, choices=["l", "r", "t", "b"])
    p.add_argument("--delta", type=float, default=0.12)
    p.add_argument("--hold", type=float, default=0.8)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--live", action="store_true")
    p.set_defaults(func=cmd_probe_ldm)

    p = sub.add_parser("fit-tone-lut", help="Fit piecewise-linear camera->LED tone curve LUT from gray ramp captures")
    p.add_argument("--sample", action="append", required=True, help="GRAY:IMAGE_PATH (e.g. 0:black.png)")
    p.add_argument("--gamma", type=float, default=2.2)
    p.add_argument("--output", required=True)
    p.set_defaults(func=cmd_fit_tone_lut)

    p = sub.add_parser("inspect-seams", help="Score uniform seams (+ optional vertical geometry) and render wall overlay")
    p.add_argument("--layout", required=True)
    p.add_argument("--image", help="Offline flat gray capture image")
    p.add_argument("--map", help="Registration map JSON")
    p.add_argument("--black-image")
    p.add_argument("--sharp-image", help="Optional sharp zoomed capture for vertical emitter-gap geometry")
    p.add_argument("--sharp-map", help="Optional registration map for sharp-image (defaults to --map)")
    p.add_argument("--tone-lut", help="Tone LUT JSON from fit-tone-lut")
    p.add_argument("--region", help="Wall pixel bbox filter: x0,y0,x1,y1")
    p.add_argument("--seam", help="Single seam ID to box out on the wall overlay")
    p.add_argument("--target-contrast", type=float, default=0.0)
    p.add_argument("--deadband", type=float, default=0.0025)
    p.add_argument("--core-half", type=float, default=2.5)
    p.add_argument("--flank-lo", type=float, default=8.0)
    p.add_argument("--flank-hi", type=float, default=16.0)
    p.add_argument("--blur-sigma", type=float, default=0.0)
    p.add_argument("--bg-level", type=int, default=140)
    p.add_argument("--ticker", default=DEFAULT_TICKER_TEXT)
    p.add_argument("--no-ticker", action="store_true")
    p.add_argument("--output-json")
    p.add_argument("--wall-overlay")
    p.add_argument("--examine-overlay", help="Optional color-free gray + pale seam number examination overlay path")
    p.add_argument("--show-overlay", action="store_true", help="Display rendered overlay on wall after measuring (requires --live)")
    p.add_argument("--config")
    p.add_argument("--session")
    p.add_argument("--black-pattern")
    p.add_argument("--locator-pattern")
    p.add_argument("--gray-pattern")
    p.add_argument("--pattern-json")
    p.add_argument("--defocus-abs", type=int, default=None)
    p.add_argument("--sharp-focus-abs", type=int, default=None)
    p.add_argument("--live", action="store_true")
    p.set_defaults(func=cmd_inspect_seams)

    p = sub.add_parser("show-overlay", help="Display diagnostic overlay on wall with animated bottom ticker")
    p.add_argument("--config", required=True)
    p.add_argument("--image", required=True)
    p.add_argument("--ticker", default=DEFAULT_TICKER_TEXT)
    p.add_argument("--no-ticker", action="store_true")
    p.add_argument("--fps", type=float, default=5.0)
    p.add_argument("--speed-px", type=int, default=14)
    p.add_argument("--seconds", type=float, default=0.0, help="0 = run until Ctrl-C")
    p.add_argument("--live", action="store_true")
    p.set_defaults(func=cmd_show_overlay)

    p = sub.add_parser("step-uniform", help="Compute one binary-search uniform seam pass from inspect-seams output")
    p.add_argument("--layout", required=True)
    p.add_argument("--inspection", required=True)
    p.add_argument("--current-patch", required=True)
    p.add_argument("--state-json")
    p.add_argument("--output-patch", required=True)
    p.add_argument("--initial-step", type=float, default=0.03)
    p.add_argument("--min-step", type=float, default=0.00375)
    p.add_argument("--bound", type=float, default=0.25)
    p.add_argument("--print-table", action="store_true")
    p.add_argument("--apply", action="store_true", help="Apply proposed patch live to HELIOS (requires --live)")
    p.add_argument("--config")
    p.add_argument("--session")
    p.add_argument("--live", action="store_true")
    p.set_defaults(func=cmd_step_uniform)

    p = sub.add_parser("converge-uniform", help="Run single-stream low-jitter uniform convergence to flat + examine overlay")
    p.add_argument("--config", required=True)
    p.add_argument("--session", required=True)
    p.add_argument("--layout", required=True)
    p.add_argument("--map", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--patterns-dir", required=True)
    p.add_argument("--tone-lut")
    p.add_argument("--black-image")
    p.add_argument("--focus-abs", type=int, default=2772)
    p.add_argument("--exposure", type=int, default=2)
    p.add_argument("--iris", type=int, default=4)
    p.add_argument("--min-zoom", type=int, default=0)
    p.add_argument("--frames", type=int, default=90)
    p.add_argument("--settle-seconds", type=float, default=1.8)
    p.add_argument("--discard-frames", type=int, default=30)
    p.add_argument("--target-contrast", type=float, default=0.0)
    p.add_argument("--deadband", type=float, default=0.0018)
    p.add_argument("--initial-step", type=float, default=0.03)
    p.add_argument("--min-step", type=float, default=0.001)
    p.add_argument("--bound", type=float, default=0.25)
    p.add_argument("--max-passes", type=int, default=12)
    p.add_argument("--overlay-pop-seconds", type=float, default=0.5)
    p.add_argument("--max-repeat-diff", type=float, default=0.0015)
    p.add_argument("--clear-first", action="store_true")
    p.add_argument("--examine-bg", type=int, default=160)
    p.add_argument("--examine-text", type=int, default=184)
    p.add_argument("--live", action="store_true")
    p.set_defaults(func=cmd_converge_uniform)

    return ap


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        args.func(args)
    except EmpressError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
