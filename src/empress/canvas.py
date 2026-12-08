"""Pattern display transports (Mac/Remote HTTP HDMI Canvas + HELIOS Still Store fallback)."""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.parse
from pathlib import Path
from typing import Any

from .helios import HeliosClient, http_request, show_media, upload_media
from .session import EmpressError

LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


def is_loopback_url(url: str) -> bool:
    """Return True if the URL targets loopback on this controller machine."""
    host = urllib.parse.urlparse(url).hostname
    return host in LOOPBACK_HOSTS


class RemoteCanvas:
    """Push native PNG patterns over HTTP to the canvas broadcaster and await fullscreen ack."""

    def __init__(
        self,
        base_url: str,
        token: str | None = None,
        ack_timeout: float = 10.0,
        require_fullscreen: bool = True,
    ) -> None:
        if not base_url:
            raise EmpressError("RemoteCanvas requires base_url")
        if not token and not is_loopback_url(base_url):
            raise EmpressError("RemoteCanvas requires bearer token for non-loopback broadcaster URLs")
        self.url = base_url.rstrip("/")
        self.token = token
        self.ack_timeout = float(ack_timeout)
        self.require_fullscreen = require_fullscreen

    def _auth_headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.token}"} if self.token else {}

    def show(self, png_path: str | Path) -> dict[str, Any]:
        raw = Path(png_path).read_bytes()
        post_headers = {**self._auth_headers(), "Content-Type": "image/png"}
        resp = json.loads(http_request(f"{self.url}/pattern", data=raw, headers=post_headers).decode("utf-8"))
        revision = resp["revision"]
        deadline = time.monotonic() + self.ack_timeout
        while time.monotonic() < deadline:
            status = json.loads(
                http_request(f"{self.url}/status", headers=self._auth_headers()).decode("utf-8")
            )
            ack = status.get("ack") or {}
            if ack.get("revision") == revision:
                if ack.get("error"):
                    raise EmpressError(f"Remote canvas render error: {ack['error']}")
                if self.require_fullscreen and not ack.get("fullscreen"):
                    raise EmpressError("Remote canvas browser is not fullscreen on the HDMI display")
                if not ack.get("visible"):
                    raise EmpressError("Remote canvas browser tab is not visible")
                return {
                    **status,
                    "transport": "remote_hdmi",
                    "sha256": hashlib.sha256(raw).hexdigest(),
                    "device_ack": True,
                    "optical_confirmation": False,
                }
            time.sleep(0.08)
        raise TimeoutError(f"Remote canvas did not acknowledge revision {revision} within {self.ack_timeout}s")


class StillStoreCanvas:
    """Fallback pattern transport via HELIOS internal Still Store REST API."""

    def __init__(
        self,
        http_url: str,
        client: HeliosClient,
        settle_seconds: float = 8.0,
    ) -> None:
        self.http_url = http_url.rstrip("/")
        self.client = client
        self.settle_seconds = float(settle_seconds)

    def show(self, png_path: str | Path) -> dict[str, Any]:
        record = upload_media(self.http_url, png_path)["attributes"]
        show_media(self.http_url, record["id"])
        if self.settle_seconds > 0:
            time.sleep(self.settle_seconds)
        tp = self.client.get_state().get("dev", {}).get("ingest", {}).get("testPattern", {})
        if (
            not tp.get("mediaEnabled")
            or tp.get("mediaLastError")
            or not str(tp.get("mediaName", "")).startswith(f"{record['media']}/")
        ):
            raise EmpressError(f"Still-store readback failed: {tp}")
        return {
            "transport": "still_store",
            "media": record,
            "device_ack": True,
            "optical_confirmation": False,
        }


def build_canvas_transport(config: dict[str, Any], helios_client: HeliosClient | None = None):
    """Construct configured pattern transport (RemoteCanvas or StillStoreCanvas)."""
    cc = config["canvas"]
    mode = cc.get("mode", "remote")
    if mode == "remote":
        remote_url = cc["remote_url"]
        token_env = cc.get("token_env", "EMPRESS_CANVAS_TOKEN")
        token = cc.get("token") or os.environ.get(token_env)
        if not token and not is_loopback_url(remote_url):
            raise EmpressError(f"Set environment variable {token_env} for non-loopback RemoteCanvas")
        return RemoteCanvas(
            base_url=remote_url,
            token=token,
            ack_timeout=float(cc.get("ack_timeout_seconds", 10.0)),
            require_fullscreen=bool(cc.get("require_fullscreen", True)),
        )
    if mode == "still":
        if helios_client is None:
            raise EmpressError("StillStoreCanvas requires an active HeliosClient")
        http_url = config["helios"].get("http")
        if not http_url:
            raise EmpressError("config.helios.http is required for still-store mode")
        return StillStoreCanvas(
            http_url=http_url,
            client=helios_client,
            settle_seconds=float(cc.get("still_settle_seconds", 8.0)),
        )
    raise EmpressError(f"Unsupported canvas mode: {mode!r}")
