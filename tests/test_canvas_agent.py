"""Tests for both Mac-hosted empress.broadcaster and standalone canvas_agent."""

from __future__ import annotations

import importlib.util
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from PIL import Image

from empress.broadcaster import create_server as create_mac_server
from empress.canvas import RemoteCanvas
from empress.session import EmpressError


def load_canvas_agent_module():
    path = Path(__file__).resolve().parents[1] / "canvas_agent" / "agent.py"
    spec = importlib.util.spec_from_file_location("empress_canvas_agent", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _spawn_fake_browser(base_url: str, render_token: str, parse_fn):
    stop_browser = threading.Event()

    def loop() -> None:
        seen_rev = 0
        while not stop_browser.is_set():
            try:
                status = json.loads(urllib.request.urlopen(f"{base_url}/status", timeout=2).read().decode())
                rev = status["revision"]
                if rev > seen_rev:
                    frame = urllib.request.urlopen(f"{base_url}/frame", timeout=2).read()
                    w, h = parse_fn(frame)
                    ack_req = urllib.request.Request(
                        f"{base_url}/ack",
                        data=json.dumps(
                            {
                                "revision": rev,
                                "error": None,
                                "canvas": [1920, 1080],
                                "pattern": [w, h],
                                "devicePixelRatio": 1,
                                "fullscreen": True,
                                "visible": True,
                            }
                        ).encode(),
                        headers={
                            "Content-Type": "application/json",
                            "X-Renderer": render_token,
                        },
                    )
                    urllib.request.urlopen(ack_req, timeout=2).read()
                    seen_rev = rev
            except Exception:
                pass
            stop_browser.wait(0.03)

    t = threading.Thread(target=loop, daemon=True)
    t.start()
    return stop_browser, t


class CanvasAgentTests(unittest.TestCase):
    def test_auth_png_validation_and_remote_canvas_ack(self) -> None:
        agent_mod = load_canvas_agent_module()
        token = "unit-test-secret-token"
        server, info = agent_mod.create_server(
            bind="127.0.0.1",
            port=0,
            token=token,
            allow_clients=["127.0.0.1"],
            require_auth=True,
        )
        port = server.server_address[1]
        base_url = f"http://127.0.0.1:{port}"
        srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
        srv_thread.start()

        try:
            req = urllib.request.Request(f"{base_url}/pattern", data=b"not-a-png", headers={"Content-Type": "image/png"})
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(req, timeout=3)
            self.assertEqual(ctx.exception.code, 403)

            req_bad = urllib.request.Request(
                f"{base_url}/pattern",
                data=b"not-a-png",
                headers={"Authorization": f"Bearer {token}", "Content-Type": "image/png"},
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx2:
                urllib.request.urlopen(req_bad, timeout=3)
            self.assertEqual(ctx2.exception.code, 400)

            stop_browser, browser_thread = _spawn_fake_browser(base_url, info["render_token"], agent_mod.parse_png_dimensions)
            try:
                with tempfile.TemporaryDirectory() as tmp:
                    png_path = Path(tmp) / "test.png"
                    Image.new("RGB", (320, 180), (0, 160, 0)).save(png_path)
                    rc = RemoteCanvas(base_url, token, ack_timeout=5.0)
                    res = rc.show(png_path)
                    self.assertTrue(res["device_ack"])
                    self.assertFalse(res["optical_confirmation"])
                    self.assertEqual(res["revision"], 1)
                    self.assertEqual(res["ack"]["pattern"], [320, 180])
            finally:
                stop_browser.set()
                browser_thread.join(timeout=2)
        finally:
            server.shutdown()
            server.server_close()
            srv_thread.join(timeout=2)

    def test_mac_hosted_broadcaster_loopback_controller_and_status(self) -> None:
        # Non-loopback URLs must still require a bearer token
        with self.assertRaises(EmpressError):
            RemoteCanvas("http://192.168.0.3:8770", token=None)

        from empress.broadcaster import parse_png_dimensions

        server, info = create_mac_server(
            bind="127.0.0.1",
            port=0,
            token=None,
            allow_renderers=["192.168.0.3"],
        )
        self.assertFalse(info["enforce_auth"])
        port = server.server_address[1]
        base_url = f"http://127.0.0.1:{port}"
        srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
        srv_thread.start()

        try:
            stop_browser, browser_thread = _spawn_fake_browser(base_url, info["render_token"], parse_png_dimensions)
            try:
                with tempfile.TemporaryDirectory() as tmp:
                    png_path = Path(tmp) / "test.png"
                    Image.new("RGB", (640, 360), (160, 160, 160)).save(png_path)
                    rc = RemoteCanvas(base_url, token=None, ack_timeout=5.0)
                    res = rc.show(png_path)
                    self.assertTrue(res["device_ack"])
                    self.assertEqual(res["revision"], 1)
                    self.assertEqual(res["renderer_last_ip"], "127.0.0.1")
                    self.assertIsNotNone(res["renderer_last_poll_age_seconds"])
                    self.assertEqual(res["ack"]["pattern"], [640, 360])
            finally:
                stop_browser.set()
                browser_thread.join(timeout=2)
        finally:
            server.shutdown()
            server.server_close()
            srv_thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
