"""Explicit module topology and seam graph construction."""

from __future__ import annotations

import copy
from typing import Any, Iterable

from .session import EmpressError, sha256_json


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def normalize_layout(config: dict[str, Any]) -> dict[str, Any]:
    """Validate wall dimensions, module geometry, and construct deterministic internal seams."""
    if not isinstance(config, dict):
        raise EmpressError("Layout config must be a JSON object")
    width = config.get("width")
    height = config.get("height")
    if not (_is_int(width) and width > 0 and _is_int(height) and height > 0):
        raise EmpressError("Positive integer raster width and height required")

    raw_modules = config.get("modules")
    if not isinstance(raw_modules, list) or not raw_modules:
        raise EmpressError("At least one physical module is required")

    modules: list[dict[str, Any]] = []
    addresses: set[tuple[str, str]] = set()
    for raw in raw_modules:
        if not isinstance(raw, dict):
            raise EmpressError("Each module entry must be an object")
        for key in ("x", "y", "width", "height"):
            if not _is_int(raw.get(key)):
                raise EmpressError(f"Module field '{key}' must be an integer pixel coordinate")
        mx, my, mw, mh = raw["x"], raw["y"], raw["width"], raw["height"]
        if mx < 0 or my < 0 or mw <= 0 or mh <= 0 or mx + mw > width or my + mh > height:
            raise EmpressError(f"Module outside raster bounds: {raw}")
        rid = str(raw["receiver"])
        mid = str(raw["id"])
        if (rid, mid) in addresses:
            raise EmpressError(f"Duplicate module address {(rid, mid)}")
        addresses.add((rid, mid))
        mod = {
            "receiver": rid,
            "id": mid,
            "x": mx,
            "y": my,
            "width": mw,
            "height": mh,
        }
        if "receiver_x" in raw and "receiver_y" in raw:
            if not (_is_int(raw["receiver_x"]) and _is_int(raw["receiver_y"])):
                raise EmpressError("receiver_x and receiver_y must be integers")
            mod["receiver_x"] = raw["receiver_x"]
            mod["receiver_y"] = raw["receiver_y"]
        modules.append(mod)

    for i, a in enumerate(modules):
        for b in modules[i + 1 :]:
            if max(a["x"], b["x"]) < min(a["x"] + a["width"], b["x"] + b["width"]) and max(
                a["y"], b["y"]
            ) < min(a["y"] + a["height"], b["y"] + b["height"]):
                raise EmpressError(f"Overlapping modules: {a} and {b}")

    seams: list[dict[str, Any]] = []
    for a in modules:
        for b in modules:
            if a is b:
                continue
            v_overlap = max(a["y"], b["y"]) < min(a["y"] + a["height"], b["y"] + b["height"])
            if a["x"] + a["width"] == b["x"] and v_overlap:
                if (a["y"], a["height"]) != (b["y"], b["height"]):
                    raise EmpressError("Partial-edge/T-junction vertical seam is not supported")
                seams.append(
                    {
                        "axis": "v",
                        "pos": b["x"],
                        "start": a["y"],
                        "span": a["height"],
                        "neg_width": a["width"],
                        "pos_width": b["width"],
                        "edges": [
                            [a["receiver"], a["id"], "r"],
                            [b["receiver"], b["id"], "l"],
                        ],
                    }
                )
            h_overlap = max(a["x"], b["x"]) < min(a["x"] + a["width"], b["x"] + b["width"])
            if a["y"] + a["height"] == b["y"] and h_overlap:
                if (a["x"], a["width"]) != (b["x"], b["width"]):
                    raise EmpressError("Partial-edge/T-junction horizontal seam is not supported")
                seams.append(
                    {
                        "axis": "h",
                        "pos": b["y"],
                        "start": a["x"],
                        "span": a["width"],
                        "neg_width": a["height"],
                        "pos_width": b["height"],
                        "edges": [
                            [a["receiver"], a["id"], "b"],
                            [b["receiver"], b["id"], "t"],
                        ],
                    }
                )

    seams.sort(key=lambda s: (s["axis"], s["pos"], s["start"]))
    for idx, seam in enumerate(seams):
        seam["id"] = str(idx)

    topology = {
        "width": width,
        "height": height,
        "modules": modules,
        "seams": seams,
    }
    layout_hash = sha256_json(topology)
    return {
        **topology,
        "ordering_verified": bool(config.get("ordering_verified", False)),
        "hash": layout_hash,
    }


def verify_inventory(layout: dict[str, Any], helios_state: dict[str, Any]) -> None:
    """Confirm live HELIOS receiver/LDM inventory and coordinates match the layout."""
    live = helios_state.get("dev", {}).get("receivers")
    if not isinstance(live, dict) or not live:
        raise EmpressError("HELIOS state missing dev.receivers")

    expected_addrs = {(str(m["receiver"]), str(m["id"])) for m in layout["modules"]}
    live_addrs = {
        (str(rid), str(mid))
        for rid, rdata in live.items()
        for mid in rdata.get("ldms", {})
    }
    if expected_addrs != live_addrs:
        missing = sorted(expected_addrs - live_addrs)
        extra = sorted(live_addrs - expected_addrs)
        raise EmpressError(
            f"Receiver/module inventory mismatch (missing={missing[:5]}, extra={extra[:5]})"
        )

    for m in layout["modules"]:
        r = live[str(m["receiver"])]
        if "receiver_x" in m and (r.get("x"), r.get("y")) != (m["receiver_x"], m["receiver_y"]):
            raise EmpressError(
                f"Receiver {m['receiver']} moved: expected ({m['receiver_x']}, {m['receiver_y']}), "
                f"got ({r.get('x')}, {r.get('y')})"
            )


def _sort_ldm_ids(ids: Iterable[str]) -> list[str]:
    return sorted((str(i) for i in ids), key=lambda s: (0, int(s)) if s.isdigit() else (1, s))


def candidate_layout_from_helios(
    helios_state: dict[str, Any],
    ldm_order_2: tuple[str, str] = ("1", "2"),
    ldm_order_4: tuple[tuple[str, str], tuple[str, str]] = (("1", "2"), ("3", "4")),
) -> dict[str, Any]:
    """Build a candidate multi-size layout from HELIOS receivers with ordering_verified=False.

    Inventory IDs alone do not prove physical LDM order inside each cabinet; visually verify
    using the generated module-verify pattern before flipping ordering_verified=True.
    """
    receivers = helios_state.get("dev", {}).get("receivers")
    if not isinstance(receivers, dict) or not receivers:
        raise EmpressError("HELIOS state has no receivers to build layout from")

    width = max(int(r["x"]) + int(r["width"]) for r in receivers.values())
    height = max(int(r["y"]) + int(r["height"]) for r in receivers.values())
    modules: list[dict[str, Any]] = []

    for rid in sorted(receivers):
        r = receivers[rid]
        rx, ry = int(r["x"]), int(r["y"])
        rw, rh = int(r["width"]), int(r["height"])
        info = r.get("info", {})
        ldms = r.get("ldms", {})
        cols = int(info.get("ldmsW") or 1)
        rows = int(info.get("ldmsH") or 1)
        if rw % cols != 0 or rh % rows != 0:
            raise EmpressError(f"Receiver {rid} dimensions {rw}x{rh} not divisible by {cols}x{rows} LDMs")
        mw, mh = rw // cols, rh // rows
        live_ids = {str(k) for k in ldms}
        if len(live_ids) != cols * rows:
            raise EmpressError(
                f"Receiver {rid} has {len(live_ids)} LDMs but info reports {cols}x{rows}"
            )

        if (cols, rows) == (2, 1) and live_ids == set(ldm_order_2):
            grid = [list(ldm_order_2)]
        elif (cols, rows) == (2, 2) and live_ids == {x for row in ldm_order_4 for x in row}:
            grid = [list(row) for row in ldm_order_4]
        else:
            ordered = _sort_ldm_ids(live_ids)
            grid = [ordered[row * cols : (row + 1) * cols] for row in range(rows)]

        for row_idx, row_ids in enumerate(grid):
            for col_idx, mid in enumerate(row_ids):
                modules.append(
                    {
                        "receiver": str(rid),
                        "id": str(mid),
                        "x": rx + col_idx * mw,
                        "y": ry + row_idx * mh,
                        "width": mw,
                        "height": mh,
                        "receiver_x": rx,
                        "receiver_y": ry,
                    }
                )

    return normalize_layout(
        {
            "width": width,
            "height": height,
            "modules": modules,
            "ordering_verified": False,
        }
    )
