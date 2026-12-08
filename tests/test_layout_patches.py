"""Tests for multi-size GP2.6 topology, seam patches, and HELIOS safety gates."""

from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path

from empress.helios import apply_patch, ensure_hdcp_none, inspect_hdmi_hdcp, save_baseline
from empress.layout import candidate_layout_from_helios, normalize_layout, verify_inventory
from empress.patches import (
    SEAM_FIELDS,
    channel_definitions,
    channel_vector_to_patch,
    check_endpoint_bounds,
    patch_to_channel_vector,
    patches_equal,
    set_seam,
    snapshot_seams,
    zero_patch,
)
from empress.session import EmpressError, Session


def make_gp26_helios_state() -> dict:
    """Synthetic 3072x960 GP2.6 HELIOS inventory (top row 2-LDM, middle/bottom rows 4-LDM)."""
    receivers = {}
    idx = 0
    for col in range(16):
        x = col * 192
        # Top row: 192x192, 2 LDMs horizontally (ldmsW=2, ldmsH=1)
        rid_top = f"8c:6d:c4:00:{idx:02x}:00"
        idx += 1
        receivers[rid_top] = {
            "x": x,
            "y": 0,
            "width": 192,
            "height": 192,
            "info": {"ldmsW": 2, "ldmsH": 1},
            "seams": {k: 0.0 for k in SEAM_FIELDS},
            "ldms": {str(i): {"seams": {k: 0.0 for k in SEAM_FIELDS}} for i in (1, 2)},
        }
        # Middle & bottom rows: 192x384, 4 LDMs (ldmsW=2, ldmsH=2)
        for y in (192, 576):
            rid = f"8c:6d:c4:00:{idx:02x}:00"
            idx += 1
            receivers[rid] = {
                "x": x,
                "y": y,
                "width": 192,
                "height": 384,
                "info": {"ldmsW": 2, "ldmsH": 2},
                "seams": {k: 0.0 for k in SEAM_FIELDS},
                "ldms": {str(i): {"seams": {k: 0.0 for k in SEAM_FIELDS}} for i in (1, 2, 3, 4)},
            }
    return {
        "dev": {
            "display": {"brightness": 50, "seamsShow": "default"},
            "ingest": {
                "boards": {
                    "MainBoard": {"vendorDesc": "MVR HELIOS PCB"},
                    "VFMC0": {"vendorDesc": "MVR DisplayPort 1.4"},
                    "VFMC1": {"vendorDesc": "MVR HDMI 2.0", "vendorPn": "VFMC_HDMI", "hdcpAllow": "both"},
                }
            },
            "receivers": receivers,
        }
    }


class FakeHeliosClient:
    def __init__(self, state: dict) -> None:
        self.state = copy.deepcopy(state)
        self.writes: list[dict] = []

    def get_state(self) -> dict:
        return copy.deepcopy(self.state)

    def set_state(self, patch: dict) -> dict:
        self.writes.append(copy.deepcopy(patch))
        dev = patch.get("dev", {})
        if "display" in dev:
            self.state["dev"]["display"].update(dev["display"])
        if "ingest" in dev and "boards" in dev["ingest"]:
            for bname, bvals in dev["ingest"]["boards"].items():
                self.state["dev"]["ingest"]["boards"][bname].update(bvals)
        if "receivers" in dev:
            for rid, rdata in dev["receivers"].items():
                if "seams" in rdata:
                    self.state["dev"]["receivers"][rid]["seams"] = copy.deepcopy(rdata["seams"])
                for mid, mdata in rdata.get("ldms", {}).items():
                    self.state["dev"]["receivers"][rid]["ldms"][mid]["seams"] = copy.deepcopy(mdata["seams"])
        return {"ok": True}


class LayoutAndPatchTests(unittest.TestCase):
    def test_gp26_3072x960_topology_and_seams(self) -> None:
        state = make_gp26_helios_state()
        layout = candidate_layout_from_helios(state)
        self.assertFalse(layout["ordering_verified"])
        self.assertEqual(layout["width"], 3072)
        self.assertEqual(layout["height"], 960)
        # 16*2=32 columns x 5 rows of 96x192 LDMs -> 31*5 = 155 vertical, 32*4 = 128 horizontal -> 283 seams
        self.assertEqual(len(layout["modules"]), 16 * (2 + 4 + 4))
        self.assertEqual(len(layout["seams"]), 155 + 128)
        self.assertTrue(all(s["neg_width"] == 96 and s["pos_width"] == 96 for s in layout["seams"] if s["axis"] == "v"))
        self.assertTrue(all(s["neg_width"] == 192 and s["pos_width"] == 192 for s in layout["seams"] if s["axis"] == "h"))
        verify_inventory(layout, state)

        # Confirm verifying ordering keeps layout hash invariant
        verified = normalize_layout({**layout, "ordering_verified": True})
        self.assertTrue(verified["ordering_verified"])
        self.assertEqual(verified["hash"], layout["hash"])

    def test_t_junction_and_overlap_rejected(self) -> None:
        with self.assertRaises(EmpressError):
            normalize_layout(
                {
                    "width": 192,
                    "height": 192,
                    "modules": [
                        {"receiver": "r1", "id": "1", "x": 0, "y": 0, "width": 96, "height": 192},
                        {"receiver": "r1", "id": "2", "x": 96, "y": 0, "width": 96, "height": 96},
                        {"receiver": "r1", "id": "3", "x": 96, "y": 96, "width": 96, "height": 96},
                    ],
                }
            )
        with self.assertRaises(EmpressError):
            normalize_layout(
                {
                    "width": 192,
                    "height": 192,
                    "modules": [
                        {"receiver": "r1", "id": "1", "x": 0, "y": 0, "width": 100, "height": 192},
                        {"receiver": "r1", "id": "2", "x": 96, "y": 0, "width": 96, "height": 192},
                    ],
                }
            )

    def test_patches_bounds_and_horizontal_gradient_block(self) -> None:
        layout = normalize_layout(
            {
                "width": 192,
                "height": 384,
                "ordering_verified": True,
                "modules": [
                    {"receiver": "r1", "id": "1", "x": 0, "y": 0, "width": 96, "height": 192},
                    {"receiver": "r1", "id": "2", "x": 96, "y": 0, "width": 96, "height": 192},
                    {"receiver": "r1", "id": "3", "x": 0, "y": 192, "width": 96, "height": 192},
                    {"receiver": "r1", "id": "4", "x": 96, "y": 192, "width": 96, "height": 192},
                ],
            }
        )
        base = {
            "dev": {
                "receivers": {
                    "r1": {
                        "seams": {k: 0.0 for k in SEAM_FIELDS},
                        "ldms": {str(i): {"seams": {k: 0.0 for k in SEAM_FIELDS}} for i in range(1, 5)},
                    }
                }
            }
        }
        h_seam = next(s for s in layout["seams"] if s["axis"] == "h")
        with self.assertRaises(EmpressError):
            set_seam(base, h_seam, -0.02, 0.03)

        defs = channel_definitions(layout)
        self.assertEqual(len(defs), 6)  # 2 vertical seams * 2 + 2 horizontal seams * 1
        vec = [0.02, -0.03, 0.01, 0.04, -0.02, 0.03]
        patch = channel_vector_to_patch(zero_patch(base), vec, layout)
        got = patch_to_channel_vector(patch, layout)
        for a, b in zip(got, vec):
            self.assertAlmostEqual(a, b, places=6)
        self.assertEqual(check_endpoint_bounds(patch, 0.15), [])

        bad = channel_vector_to_patch(zero_patch(base), [0.20, 0.0, 0.0, 0.0, 0.0, 0.0], layout)
        self.assertTrue(len(check_endpoint_bounds(bad, 0.15)) >= 2)

    def test_helios_hdcp_and_guarded_apply_gates(self) -> None:
        state = make_gp26_helios_state()
        client = FakeHeliosClient(state)
        boards = inspect_hdmi_hdcp(client.get_state())
        self.assertEqual(boards["VFMC1"]["hdcpAllow"], "both")
        after_hdcp = ensure_hdcp_none(client)
        self.assertEqual(after_hdcp["VFMC1"]["hdcpAllow"], "none")

        layout_unverified = candidate_layout_from_helios(client.get_state())
        layout_verified = normalize_layout({**layout_unverified, "ordering_verified": True})

        with tempfile.TemporaryDirectory() as tmp:
            session = Session(Path(tmp) / "s1")
            zero = snapshot_seams(client.get_state())
            # Must fail without baseline
            with self.assertRaises(EmpressError):
                apply_patch(session, client, layout_verified, zero, live=True, settle_seconds=0)

            baseline = save_baseline(session, client, layout_verified)
            self.assertTrue(patches_equal(baseline, zero))

            # Must fail if live=False or ordering_verified=False
            with self.assertRaises(EmpressError):
                apply_patch(session, client, layout_verified, zero, live=False, settle_seconds=0)
            with self.assertRaises(EmpressError):
                apply_patch(session, client, layout_unverified, zero, live=True, settle_seconds=0)

            # Out-of-bounds patch rejected
            seam0 = next(s for s in layout_verified["seams"] if s["axis"] == "v")
            over = set_seam(zero, seam0, 0.25, 0.25)
            with self.assertRaises(EmpressError):
                apply_patch(session, client, layout_verified, over, endpoint_bound=0.15, live=True, settle_seconds=0)

            # Valid patch succeeds and verifies readback + seamsShow=default
            client.state["dev"]["display"]["seamsShow"] = "factory"
            good = set_seam(zero, seam0, -0.05, 0.02)
            readback = apply_patch(session, client, layout_verified, good, endpoint_bound=0.15, live=True, settle_seconds=0)
            self.assertTrue(patches_equal(readback, good))
            self.assertEqual(client.state["dev"]["display"]["seamsShow"], "default")

            # External modification on HELIOS must abort next write
            client.state["dev"]["receivers"][seam0["edges"][0][0]]["ldms"][seam0["edges"][0][1]]["seams"]["l"] = 0.09
            with self.assertRaises(EmpressError):
                apply_patch(session, client, layout_verified, zero, endpoint_bound=0.15, live=True, settle_seconds=0)


if __name__ == "__main__":
    unittest.main()
