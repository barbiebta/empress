# HDMI Pattern Broadcaster (`Mac` or `Windows`)

## Recommended: Broadcast from this Mac (Zero Setup on Windows)

Run the broadcaster directly on this Mac (`192.168.0.250:8770`):

```sh
/Users/bta/Documents/empresssss/.venv/bin/empress serve-canvas --allow-renderer 192.168.0.3
```

Then on the Windows HDMI computer (`192.168.0.3`):
1. Set Windows display scaling on the HELIOS HDMI output to **100%** and native resolution (e.g. `3840x2160` at `60Hz`), with HELIOS scaling disabled (`none`) and HDMI `hdcpAllow = "none"`.
2. Open Chrome or Edge to `http://192.168.0.250:8770`.
3. Move that browser window onto the HELIOS HDMI monitor and click **Fullscreen on HDMI display**.

The local Mac controller talks to `http://127.0.0.1:8770` (`config/example.json` default) while `192.168.0.3` fetches the latest PNG over LAN in ~150 ms end-to-end.

---

## Optional: Standalone Receiver on Windows (`canvas_agent/agent.py`)

If you later want to host the receiver directly on Windows instead of the Mac, copy `canvas_agent/` to `192.168.0.3` and run (Python 3 stdlib only):

```powershell
$env:EMPRESS_CANVAS_TOKEN = "replace-with-a-long-random-secret"
py -3 agent.py --bind 192.168.0.3 --port 8770
```
Open `http://127.0.0.1:8770` in fullscreen on Windows and set `canvas.remote_url = "http://192.168.0.3:8770"` in your Mac config.
