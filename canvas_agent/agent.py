"""Standalone zero-dependency HDMI pattern broadcaster (optional Windows-local mode).

Prefer running `empress serve-canvas --allow-renderer 192.168.0.3` on the Mac so the
Windows machine only has to open http://192.168.0.250:8770 in a browser.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import secrets
import struct
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
MAX_BYTES = 16 * 1024 * 1024
MAX_DIM = 16384


def parse_png_dimensions(raw: bytes) -> tuple[int, int]:
    """Validate PNG signature + IHDR chunk and return (width, height)."""
    if len(raw) < 24 or raw[:8] != PNG_SIGNATURE or raw[12:16] != b"IHDR":
        raise ValueError("Valid PNG image with IHDR required")
    width, height = struct.unpack(">II", raw[16:24])
    if not (0 < width <= MAX_DIM and 0 < height <= MAX_DIM):
        raise ValueError(f"PNG dimensions out of range: {width}x{height}")
    return width, height


def create_server(
    bind: str = "127.0.0.1",
    port: int = 8770,
    token: str | None = None,
    allow_clients: list[str] | None = None,
    require_auth: bool = True,
) -> tuple[ThreadingHTTPServer, dict]:
    """Create the canvas HTTP server without starting serve_forever (testable)."""
    if require_auth and not token:
        raise SystemExit("Set EMPRESS_CANVAS_TOKEN (or pass --insecure-no-auth for local testing)")

    render_token = secrets.token_urlsafe(24)
    allowed = set(allow_clients or [])
    lock = threading.Lock()
    state = {
        "revision": 0,
        "png": b"",
        "width": 0,
        "height": 0,
        "sha256": "",
        "ack": {},
    }
    html_template = Path(__file__).with_name("canvas.html").read_text(encoding="utf-8")
    html_bytes = html_template.replace("__TOKEN__", render_token).encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def _reply(self, payload: bytes | dict, status: int = 200, mime: str = "application/json") -> None:
            raw = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _is_local(self) -> bool:
            return self.client_address[0] in ("127.0.0.1", "::1")

        def _client_allowed(self) -> bool:
            return not allowed or self._is_local() or self.client_address[0] in allowed

        def _authorized(self) -> bool:
            if not self._client_allowed():
                return False
            if not require_auth:
                return True
            header = self.headers.get("Authorization", "")
            return secrets.compare_digest(header, f"Bearer {token}")

        def do_GET(self) -> None:
            if self.path == "/" and self._is_local():
                return self._reply(html_bytes, mime="text/html; charset=utf-8")
            if self.path == "/frame" and self._is_local():
                with lock:
                    png = state["png"]
                return self._reply(png, mime="image/png")
            if self.path == "/status" and (self._is_local() or self._authorized()):
                with lock:
                    meta = {k: v for k, v in state.items() if k != "png"}
                return self._reply(meta)
            self._reply({"error": "Forbidden or unknown route"}, status=403)

        def do_POST(self) -> None:
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                return self._reply({"error": "Invalid Content-Length"}, status=400)
            if not 0 < length <= MAX_BYTES:
                return self._reply({"error": "Invalid payload size"}, status=400)

            if self.path == "/pattern":
                if not self._authorized():
                    return self._reply({"error": "Unauthorized"}, status=403)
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
                if not self._is_local() or not secrets.compare_digest(
                    self.headers.get("X-Renderer", ""), render_token
                ):
                    return self._reply({"error": "Unauthorized renderer ack"}, status=403)
                data = json.loads(self.rfile.read(length).decode("utf-8"))
                with lock:
                    if data.get("revision") == state["revision"]:
                        state["ack"] = data
                return self._reply({"ok": True})

            self._reply({"error": "Forbidden or unknown route"}, status=403)

        def log_message(self, format: str, *args) -> None:
            pass

    server = ThreadingHTTPServer((bind, port), Handler)
    return server, {"render_token": render_token, "state": state}


def main() -> None:
    parser = argparse.ArgumentParser(description="Empress standalone HDMI pattern broadcaster")
    parser.add_argument("--bind", default="127.0.0.1", help="Bind IP address (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8770, help="Listen port (default 8770)")
    parser.add_argument("--token-env", default="EMPRESS_CANVAS_TOKEN", help="Env var holding bearer secret")
    parser.add_argument(
        "--allow-client",
        action="append",
        default=[],
        help="Optional client IP allowlist for /pattern and /status (repeatable)",
    )
    parser.add_argument(
        "--insecure-no-auth",
        action="store_true",
        help="Disable bearer token requirement (local loopback testing only)",
    )
    args = parser.parse_args()
    token = None if args.insecure_no_auth else os.environ.get(args.token_env)
    server, _ = create_server(
        bind=args.bind,
        port=args.port,
        token=token,
        allow_clients=args.allow_client,
        require_auth=not args.insecure_no_auth,
    )
    actual_port = server.server_address[1]
    print(
        f"Listening on {args.bind}:{actual_port}. Open http://127.0.0.1:{actual_port} "
        "on the HDMI display and click Fullscreen.",
        flush=True,
    )
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
