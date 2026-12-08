"""HDMI pattern broadcaster: serves the fullscreen renderer page and accepts PNG patterns.

Designed to run directly on the controller Mac (e.g. 192.168.0.250:8770) so the Windows
HDMI machine (192.168.0.3) only needs to open http://192.168.0.250:8770 in Chrome/Edge
and click Fullscreen — no SSH or Python setup required on Windows.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import secrets
import socket
import struct
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Iterable

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
MAX_BYTES = 16 * 1024 * 1024
MAX_DIM = 16384
LOCAL_ADDRS = {"127.0.0.1", "::1", "::ffff:127.0.0.1"}


def _normalize_ip(addr: str) -> str:
    return addr[7:] if addr.startswith("::ffff:") else addr


def parse_png_dimensions(raw: bytes) -> tuple[int, int]:
    """Validate PNG signature + IHDR chunk and return (width, height)."""
    if len(raw) < 24 or raw[:8] != PNG_SIGNATURE or raw[12:16] != b"IHDR":
        raise ValueError("Valid PNG image with IHDR required")
    width, height = struct.unpack(">II", raw[16:24])
    if not (0 < width <= MAX_DIM and 0 < height <= MAX_DIM):
        raise ValueError(f"PNG dimensions out of range: {width}x{height}")
    return width, height


def detect_lan_ipv4s() -> list[str]:
    """Return non-loopback IPv4 addresses on this host for displaying browser URLs."""
    ips: list[str] = []
    try:
        out = subprocess.check_output(["ifconfig"], text=True, stderr=subprocess.DEVNULL, timeout=3)
        for match in re.findall(r"\binet\s+(\d+\.\d+\.\d+\.\d+)\b", out):
            if match != "127.0.0.1" and match not in ips:
                ips.append(match)
    except Exception:
        pass
    if not ips:
        try:
            hostname = socket.gethostname()
            for info in socket.getaddrinfo(hostname, None, socket.AF_INET):
                addr = info[4][0]
                if addr != "127.0.0.1" and addr not in ips:
                    ips.append(addr)
        except Exception:
            pass
    return ips


def create_server(
    bind: str = "0.0.0.0",
    port: int = 8770,
    token: str | None = None,
    allow_renderers: Iterable[str] | None = None,
    allow_controllers: Iterable[str] | None = None,
    require_auth: bool | None = None,
) -> tuple[ThreadingHTTPServer, dict]:
    """Create the broadcaster HTTP server without starting serve_forever.

    Access policy:
    - Renderer routes (GET /, GET /frame, POST /ack): loopback + explicit `allow_renderers`.
    - Controller route (POST /pattern): loopback + explicit `allow_controllers`.
      If `require_auth` is None, bearer auth is enforced whenever `token` is provided or any
      non-loopback controller IP is allowlisted; loopback-only controller writes work without
      a token when `token is None`.
    - Status route (GET /status): allowed for any permitted renderer or authorized controller.
    """
    renderer_set = {_normalize_ip(ip) for ip in (allow_renderers or [])}
    controller_set = {_normalize_ip(ip) for ip in (allow_controllers or [])}
    remote_controllers = {ip for ip in controller_set if ip not in LOCAL_ADDRS}
    enforce_auth = (bool(token) or bool(remote_controllers)) if require_auth is None else bool(require_auth)
    if enforce_auth and not token:
        raise SystemExit("Bearer token required when auth is enabled or remote controllers are allowed")

    render_token = secrets.token_urlsafe(24)
    lock = threading.Lock()
    state: dict = {
        "revision": 0,
        "png": b"",
        "width": 0,
        "height": 0,
        "sha256": "",
        "ack": {},
        "renderer_last_ip": None,
        "renderer_last_poll_monotonic": None,
    }
    html_template = Path(__file__).with_name("canvas.html").read_text(encoding="utf-8")
    html_bytes = html_template.replace("__TOKEN__", render_token).encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def _client_ip(self) -> str:
            return _normalize_ip(self.client_address[0])

        def _is_local(self) -> bool:
            return self.client_address[0] in LOCAL_ADDRS or self._client_ip() == "127.0.0.1"

        def _renderer_allowed(self) -> bool:
            return self._is_local() or self._client_ip() in renderer_set

        def _controller_allowed(self) -> bool:
            return self._is_local() or self._client_ip() in controller_set

        def _controller_authorized(self) -> bool:
            if not self._controller_allowed():
                return False
            if not enforce_auth:
                return True
            header = self.headers.get("Authorization", "")
            return secrets.compare_digest(header, f"Bearer {token}")

        def _touch_renderer(self) -> None:
            with lock:
                state["renderer_last_ip"] = self._client_ip()
                state["renderer_last_poll_monotonic"] = time.monotonic()

        def _reply(self, payload: bytes | dict, status: int = 200, mime: str = "application/json") -> None:
            raw = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/":
                if not self._renderer_allowed():
                    return self._reply({"error": "Renderer IP not allowlisted"}, status=403)
                self._touch_renderer()
                return self._reply(html_bytes, mime="text/html; charset=utf-8")

            if self.path == "/frame":
                if not self._renderer_allowed():
                    return self._reply({"error": "Renderer IP not allowlisted"}, status=403)
                self._touch_renderer()
                with lock:
                    png = state["png"]
                return self._reply(png, mime="image/png")

            if self.path == "/status":
                is_renderer = self._renderer_allowed()
                if not (is_renderer or self._controller_authorized()):
                    return self._reply({"error": "Unauthorized"}, status=403)
                if is_renderer and not self._is_local():
                    self._touch_renderer()
                now = time.monotonic()
                with lock:
                    last_mono = state["renderer_last_poll_monotonic"]
                    meta = {
                        "revision": state["revision"],
                        "width": state["width"],
                        "height": state["height"],
                        "sha256": state["sha256"],
                        "ack": state["ack"],
                        "renderer_last_ip": state["renderer_last_ip"],
                        "renderer_last_poll_age_seconds": (
                            round(now - last_mono, 2) if last_mono is not None else None
                        ),
                    }
                return self._reply(meta)

            self._reply({"error": "Unknown route"}, status=404)

        def do_POST(self) -> None:
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                return self._reply({"error": "Invalid Content-Length"}, status=400)
            if not 0 < length <= MAX_BYTES:
                return self._reply({"error": "Invalid payload size"}, status=400)

            if self.path == "/pattern":
                if not self._controller_authorized():
                    return self._reply({"error": "Unauthorized controller"}, status=403)
                raw = self.rfile.read(length)
                try:
                    w, h = parse_png_dimensions(raw)
                except ValueError as exc:
                    return self._reply({"error": str(exc)}, status=400)
                digest = hashlib.sha256(raw).hexdigest()
                with lock:
                    state["revision"] += 1
                    state["png"] = raw
                    state["width"] = w
                    state["height"] = h
                    state["sha256"] = digest
                    state["ack"] = {}
                    rev = state["revision"]
                return self._reply({"revision": rev, "width": w, "height": h, "sha256": digest})

            if self.path == "/ack":
                if not self._renderer_allowed() or not secrets.compare_digest(
                    self.headers.get("X-Renderer", ""), render_token
                ):
                    return self._reply({"error": "Unauthorized renderer ack"}, status=403)
                data = json.loads(self.rfile.read(length).decode("utf-8"))
                self._touch_renderer()
                with lock:
                    if data.get("revision") == state["revision"]:
                        state["ack"] = data
                return self._reply({"ok": True})

            self._reply({"error": "Unknown route"}, status=404)

        def log_message(self, format: str, *args) -> None:
            pass

    server = ThreadingHTTPServer((bind, port), Handler)
    return server, {"render_token": render_token, "state": state, "enforce_auth": enforce_auth}


def serve_forever(
    bind: str = "0.0.0.0",
    port: int = 8770,
    token: str | None = None,
    allow_renderers: Iterable[str] | None = None,
    allow_controllers: Iterable[str] | None = None,
    require_auth: bool | None = None,
) -> None:
    """Start the broadcaster and print the local + LAN URLs."""
    renderers = list(allow_renderers or [])
    server, meta = create_server(
        bind=bind,
        port=port,
        token=token,
        allow_renderers=renderers,
        allow_controllers=allow_controllers,
        require_auth=require_auth,
    )
    actual_port = server.server_address[1]
    lan_ips = detect_lan_ipv4s()
    print(f"Empress canvas broadcaster listening on {bind}:{actual_port}", flush=True)
    print(f"  Controller URL: http://127.0.0.1:{actual_port} (auth={'bearer' if meta['enforce_auth'] else 'loopback-only'})", flush=True)
    for ip in lan_ips:
        print(f"  Windows HDMI browser URL: http://{ip}:{actual_port}", flush=True)
    if renderers:
        print(f"  Allowed renderer IPs: {', '.join(renderers)}", flush=True)
    print("Open the browser URL on the Windows HDMI display, set scaling 100%, and click Fullscreen.", flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Empress HDMI pattern broadcaster")
    parser.add_argument("--bind", default="0.0.0.0", help="Bind IP (default 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8770, help="Listen port (default 8770)")
    parser.add_argument(
        "--allow-renderer",
        action="append",
        default=[],
        help="Allowlisted Windows HDMI browser IP(s), e.g. 192.168.0.3 (repeatable)",
    )
    parser.add_argument(
        "--allow-controller",
        action="append",
        default=[],
        help="Optional remote controller IP(s) permitted to POST /pattern (requires bearer token)",
    )
    parser.add_argument(
        "--token-env",
        default="EMPRESS_CANVAS_TOKEN",
        help="Env var holding optional bearer token for POST /pattern",
    )
    args = parser.parse_args()
    token = os.environ.get(args.token_env)
    serve_forever(
        bind=args.bind,
        port=args.port,
        token=token,
        allow_renderers=args.allow_renderer,
        allow_controllers=args.allow_controller,
    )


if __name__ == "__main__":
    main()
