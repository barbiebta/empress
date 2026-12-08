# Empress

Clean, self-contained LED wall seam-correction toolkit targeting:
- **HELIOS** processor at `192.168.0.51` (WebSocket JSON-RPC + Still Store fallback)
- **Tenveo 4K USB camera** via macOS AVFoundation (`4K UVC Camera` numeric index lookup + optional `uvc-util` USB UVC controls)
- **Mac-hosted HDMI pattern broadcaster** (`empress serve-canvas`, e.g. `192.168.0.250:8770`) viewed in fullscreen Chrome/Edge on the Windows HDMI laptop (`192.168.0.3`) — no SSH or Python install required on Windows.

Built around a **simulated-eye signed-contrast zero-crossing loop** with robust partial-view ArUco registration, measured black-frame subtraction, displaced in-tile control strips, motion/occlusion guards, and pluggable **anchor** support for future geometric-adjustment integration (`total = anchor + visual_residual`).

## Quick Start

```sh
# 1. Run offline synthetic verification suite (no lab hardware touched)
.venv/bin/python -m unittest discover -s tests -v

# 2. Start the pattern broadcaster on this Mac (leave running in a terminal tab)
.venv/bin/empress serve-canvas --allow-renderer 192.168.0.3
# Then on the Windows HDMI machine (192.168.0.3):
#   - Set HDMI display scaling to 100% at native resolution
#   - Open http://192.168.0.250:8770 in Chrome/Edge on the HDMI monitor
#   - Click "Fullscreen on HDMI display"

# 3. Discover HELIOS inventory & check/set HDMI HDCP=none (when ready for live check)
.venv/bin/empress discover --config config/example.json --output session/state.json --candidate-layout session/layout.json --set-hdcp-none --live

# 4. Check Tenveo USB camera capture
.venv/bin/empress check-camera --config config/example.json --output-dir session/cam-check --live

# 5. Generate native-resolution patterns & visually verify physical module ordering
.venv/bin/empress make-patterns --layout session/layout.json --output-dir session/patterns
.venv/bin/empress show --config config/example.json --image session/patterns/module_verify.png --live

# 6. Supervised dry-run (no HELIOS seam writes)
.venv/bin/empress dry-run --session session/dry01 --config config/example.json --layout session/layout.json --live

# 7. Unattended simulated-eye run (requires ordering_verified: true in session/layout.json)
.venv/bin/empress run-eye --session session/eye01 --config config/example.json --layout session/layout.json --live
```
