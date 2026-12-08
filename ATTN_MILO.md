# ATTN: MILO — Step-by-Step Pipeline, Failure Diagnosis, and Benchmark Findings

**Date:** 2026-12-08  
**Repo:** `barbiebta/empress` (`empresssss` workspace)  
**Scope:** Exact live seam-correction pipeline that ran (`live-eye01`), post-run comparison against the operator's manually corrected wall (`operator-baseline-suggestion.json`), controlled 5-pose optical & geometric benchmark (`bench-manual01`), honest moiré/Nyquist findings, and the concrete fix path.

---

## 1. Hardware & System Architecture

- **LED Wall:** `3072 × 960` native canvas (`48` HELIOS GP2.6 receivers, `283` total module/cabinet seams). Physical LDM module ordering inside receivers was optically verified via isolated `probe-ldm` flashes + amplified diff frames (`layout.ordering_verified = true`, zero mismatch).
- **Processor (`HELIOS`):** WebSocket JSON-RPC + REST still store (`VFMC1.hdcpAllow = "none"`, verified before every run). Seam fields are per-LDM `l`, `ld`, `r`, `rd`, `t`, `td`, `b`, `bd` (horizontal gradients `td`/`bd` intentionally kept `0`; vertical seams use base `l`/`r` + linear slope `ld`/`rd`).
- **Pattern Canvas:** Local Python HTTP broadcaster (`broadcaster.py`) pushes native `3072 × 960` PNGs over LAN to a fullscreen Chromium/Edge canvas renderer (`3840 × 2160`, `devicePixelRatio = 1`) feeding HELIOS HDMI input.
- **Camera:** Tenveo 4K USB PTZ (`4K UVC Camera`, AVFoundation `0`, `3840 × 2160 @ 30fps UYVY422` via `UVCStream` + `bin/uvc-util` USB UVC controls; concurrent `ffplay` live preview window stays open without contention).

---

## 2. Exact Step-by-Step Pipeline (What Ran on `live-eye01`)

Each stationary camera stage in `UnattendedEyeRunner` (`src/empress/runner.py`) executed the following deterministic loop:

1. **Optics & Brightness Lock:**
   - HELIOS set to `brightness = 75` (to suppress shop ambient light); manual UVC optics locked (`auto-exposure-mode=1`, `exposure-time-abs=4`, `iris-abs=5`, `gain=0`, `auto-focus=false`, `focus-abs=2167`, `auto-white-balance-temp=false`, `white-balance-temp=56`).
2. **Spatial Registration (`locator.png` + `black.png`):**
   - Display `990` ArUco `DICT_5X5_1000` markers (`21×21`, step `56` wall px) and `black.png`, average `30` motion-guarded frames (`motion_max_fraction == 0.0`), subtract black, and fit a normalized **quartic (`degree=4`)** wall-pixel → camera-pixel polynomial (`registration.py`) with `CORNER_REFINE_CONTOUR` + LOO validation.
3. **Photometric Seam Scoring (`EyeScorer` on `gray160.png`):**
   - Average `30` frames on flat `gray160` (`2` repeats per measurement), subtract `black`, convert RGB to Rec.709 float32 luminance **directly in camera encoding space (no gamma/response linearization)**.
   - Sample **8 narrow 5-px-long strips** per seam (`4` along the body at `12.5%, 37.5%, 62.5%, 87.5%` + `4` near the corners at `3` and `11` wall px from both ends).
   - At each strip, compute `(core - flank) / flank` (`core = ±1.5` wall px, `flank = 7..11` wall px) and **subtract** the mean of two displaced "in-tile controls" (`±24` wall px into neighboring modules).
   - Project 8 bands onto scalar channels (`1` constant channel for `H`, `2` endpoints for `V` weighted least squares).
4. **Probe Calibration (`const_pos/neg`, `diff_pos/neg` at `±0.04`):**
   - `+0.04` is a small temporary probe step written to all active seams (`+0.04` uniform and `±0.04` top-vs-bottom differential) to verify each channel's optical polarity (`response_sign`) and contrast sensitivity (`own_gain ≈ 0.24`).
5. **Closed-Loop Zero-Crossing (`10–16` passes):**
   - Apply `current ± power` (initial step `0.04`), re-measure `gray160`, halve `power` down to `0.0025` whenever signed error crosses zero (`ZeroCrossingController`), chaining across 6+ stationary views (`280 / 283` seams solved).

### What the camera reported vs. reality
- Internally, the loop reduced active-channel photometric RMS cleanly on every stage (`0.01267 → 0.00261` center-lower, `0.01100 → 0.00157` right-lower, etc.).
- Yet on real viewing, the result looked **"very, very bad — way, way off"** to the human eye.

---

## 3. Comparison Against Operator Manual Ground Truth

After the operator manually corrected the wall ("night and day better"), we snapshotted the live HELIOS state (`sessions/bench-manual01/operator-baseline-suggestion.json`) and compared all `283` seams against the eye run (`final-eye-seams.json`):

- **Operator Manual Seams (`464` nonzero LDM fields, `0 / 283` asymmetric pairs):**
  - Almost entirely **negative** (darkening physically tight/bright module seams):
    - `H`: `114/128` nonzero (`min=-0.07`, `med|x|=0.050`, `max=+0.030`; `in-cab mean=-0.033`, `inter-cab mean=-0.042`).
    - `V`: `107/155` nonzero (`min=-0.12`, `med|x|=0.040`, `max=+0.020`; `in-cab mean=-0.017`, `inter-cab mean=-0.043`).
  - Only **`13` vertical gradients (`ld`/`rd`)** were non-zero (`max=0.17`, median `|x|=0.03`).
- **Automated Eye Run (`846` nonzero fields) vs. Operator Manual:**
  - The raw correlation was real (`H: r=+0.455`, `V mean: r=+0.593`), proving the pipeline was reading real physical seams, **but** two systematic failures ruined it:
    1. **Systematic positive bias across the wall (`eye_mid - man_mid`):** `+0.0203` on H, `+0.0344` on V (`+0.0415` on inter-cab V), uniform across left/mid/right X positions (`+0.038 / +0.034 / +0.032`).
    2. **Runaway vertical gradients (`296` nonzero `ld`/`rd` up to `±0.76`, `grad std = 0.1025`):** alternating top/bottom sign tile by tile (e.g., seam `211/212` `±0.40/±0.36`, seam `187` pinning at `+0.38/-0.38` = `-0.76` gradient) as the closed loop chased moiré and corner strips.

---

## 4. Controlled 5-Pose Benchmark (`bench-manual01`)

To separate camera vision limits from scoring/optics bugs, we captured `15`-frame motion-free (`mot = 0.0000`) 16-bit PNGs of **Operator Manual (`MAN`)**, **Zeroed Seams (`ZERO`)**, and **`+0.04` Probe (`PROBE`)** without moving the camera inside each pose:

- **Pose 1 — `center_z0`** (`pan=46670400, tilt=22968000, zoom=0`): `504` markers, 4 focuses (`sharp=2165`, `def1=2145`, `def2=2120`, `def3=2085`) at `b=75`, plus full `black..gray240` ramp at `b=50` for camera linearization.
- **Poses 2 & 3 — `shift_L_z0` & `shift_R_z0`** (`497` & `516` markers): pan/tilt shifted so moiré shifts phase across overlapping seams (`def1`, `def2`).
- **Pose 4 — `center_z350`** (`zoom=349`, `212` markers, `rms=1.52 px`): `sharp=2842`, `def1=2807`, `def2=2772` at `b=75` & `b=50`.
- **Pose 5 — `center_z600`** (`zoom=599`, `104` markers, `rms=1.20 px`): `sharp=3411`, `def1=3366` at `b=75` — individual LEDs clearly resolved.

### Camera Tone Response Measured on Wall (`center_z0 b=50 def1`)
- `gray=0`: `cam_Y=10.60` → `(g/255)^2.2 = 0.0000`
- `gray=64`: `cam_Y=36.99` → `0.0478`
- `gray=112`: `cam_Y=75.91` → `0.1636`
- `gray=160`: `cam_Y=110.22` → `0.3587`
- `gray=208`: `cam_Y=140.87` → `0.6388`
- `gray=240`: `cam_Y=158.64` → `0.8751`

### Benchmark Results (`ZERO`-wall prediction vs. Operator Manual Seams, gain-calibrated via `+0.04` probe)

| Method | `nH` | `r_H` | `sgnH` | `biasH` | `rmsH` | `nV` | `r_V` | `sgnV` | `biasV` | `rmsV` | `r_VG` | `rmsVG` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1. Old `EyeScorer`** (`z0 def1`, `±24` ctrl, 8 strips, raw) | `67` | `+0.269` | `77%` | `+0.0257` | `0.0475` | `66` | `+0.571` | `68%` | `+0.0232` | `0.0382` | `+0.322` | `0.0657` |
| **2a. `z0 def1` strips, `ctrl=True`, raw** | `67` | `+0.077` | `65%` | `+0.0151` | `0.0704` | `66` | `+0.527` | `76%` | `+0.0227` | `0.0452` | `+0.158` | `0.0966` |
| **2b. `z0 def1` strips, `ctrl=False`, raw** | `67` | `+0.062` | `68%` | `+0.0102` | `0.0648` | `68` | `+0.472` | `78%` | `+0.0185` | `0.0465` | `+0.203` | `0.0847` |
| **2c. `z0 def1` DENSE interior (`ctrl=False`), raw** | `67` | `+0.366` | `82%` | `+0.0128` | `0.0313` | `68` | `+0.643` | `84%` | `+0.0126` | `0.0321` | `+0.455` | `0.0625` |
| **2d. `z0 def1` DENSE + LUT** | `67` | `+0.416` | `88%` | `+0.0105` | `0.0300` | `68` | `+0.672` | `90%` | `+0.0094` | `0.0301` | `+0.454` | `0.0655` |
| **2e. `z0 def1` DENSE + LUT + `σ=1.5` blur** | `67` | `+0.469` | `95%` | `+0.0153` | `0.0280` | `68` | `+0.803` | `94%` | `+0.0108` | `0.0200` | `+0.560` | `0.0459` |
| **3. `z0` focus=`sharp` (`2165`), DENSE c2.5 LUT** | `67` | `+0.402` | `80%` | `+0.0198` | `0.0346` | `68` | `+0.776` | `92%` | `+0.0116` | `0.0220` | `+0.464` | `0.0765` |
| **3. `z0` focus=`def2` (`2120`), DENSE c2.5 LUT** | `67` | `+0.564` | `95%` | `+0.0170` | `0.0258` | `68` | `+0.832` | `88%` | `+0.0162` | `0.0211` | `+0.554` | `0.0364` |
| **3. `z0` focus=`def3` (`2085`), DENSE c2.5 LUT** | `67` | `+0.513` | `90%` | `+0.0263` | `0.0325` | `68` | `+0.824` | `90%` | `+0.0246` | `0.0295` | `+0.472` | `0.0237` |
| **3e. `z0` MULTI-FOCUS `avg(def1,2,3)`** | `67` | `+0.583` | `97%` | `+0.0187` | `0.0263` | `68` | `+0.801` | `94%` | `+0.0176` | `0.0230` | `+0.554` | `0.0339` |
| **4. 3-VIEW `z0` (`def2`) DENSE c2.5 LUT** | **`87`** | **`+0.637`** | **`95%`** | `+0.0191` | `0.0259` | **`97`** | **`+0.833`** | **`93%`** | `+0.0188` | `0.0231` | **`+0.660`** | **`0.0309`** |
| **6a. `z350 sharp` (`2842`) DENSE c2.5 LUT** | `30` | `+0.585` | `93%` | `-0.0167` | `0.0493` | `22` | `+0.418` | `100%` | **`-0.1688`** | `0.1809` | `+0.018` | `0.1257` |
| **6b. `z350 def1` (`2807`) `b=75` DENSE c2.5 LUT** | **`30`** | **`+0.669`** | **`96%`** | **`+0.0055`** | **`0.0169`** | `22` | `+0.729` | **`95%`** | `+0.0146` | `0.0207` | `+0.409` | `0.0297` |
| **6d. `z350 def1` (`2807`) `b=50` DENSE c2.5 LUT** | `30` | `+0.550` | `96%` | `+0.0048` | `0.0197` | `22` | `+0.790` | `95%` | `+0.0124` | `0.0186` | `+0.143` | `0.0431` |
| **7b. `z600 def1` (`3366`) `b=75` DENSE c2.5 LUT** | `12` | `+0.607` | `91%` | `+0.0013` | `0.0187` | **`7`** | **`+0.918`** | **`100%`** | **`+0.0037`** | **`0.0107`** | — | — |

### Residual Error Checked Directly on Operator's Live Manual Wall (`MANUAL`-wall zero-check)
- **Old `EyeScorer`:** `H bias=+0.0242 std=0.0444` | `V bias=+0.0202 std=0.0239` | `VG std=0.0582`
- **`z0 def2` DENSE:** `H bias=+0.0129 std=0.0145` | `V bias=+0.0110 std=0.0116` | `VG std=0.0322`
- **`z0 def3` DENSE:** `H bias=+0.0092 std=0.0093` | `V bias=+0.0062 std=0.0061` | `VG std=0.0204`
- **`3-VIEW z0 (def2)`:** `H bias=+0.0111 std=0.0128` | `V bias=+0.0110 std=0.0093` | `VG std=0.0278`
- **`z350 def1` (`b=75`):** `H bias=+0.0040 std=0.0150` | `V bias=+0.0115 std=0.0139` | `VG std=0.0310`

### Averaged Cross-Seam Profiles — Why There Is Always a `~+0.01` Residual
Looking at the linearized cross-seam luminance profile averaged over all seams (`z0_def2` and `z350_def2`):
- **Unmodified `ZERO` wall:** `H_all = +0.0132` (`z0`) / `+0.0157` (`z350`); `V_inter = +0.0130` (`z0`) / `+0.0124` (`z350`) excess brightness at offset `0.0` (physically compressed/bright module seams).
- **Operator `MAN` wall:** `H_all = -0.0060` (`z0`) / `-0.0109` (`z350`); `V_in_cab = -0.0037` (`z0`) / `-0.0044` (`z350`); `V_inter = -0.0048` (`z0`) / `-0.0055` (`z350`).
- **Takeaway:** A flat-to-human-eyes LED wall sits slightly **below** `0.0` integrated camera luminance (`-0.4%` to `-0.6%` relative contrast ≈ **`-0.010` to `-0.015` HELIOS units**), partly because slight negative seam masking hides physical inter-module seams better than any bright edge, and partly because sharp-gap black trenches subtract light when not blurred.

---

## 5. Moiré, Optical Defocus, & Geometric Findings

1. **Previous "defocus" (`focus=2167`) was actually dead sharp:**
   - Tenveo `auto-focus` at `zoom=0` settled at `2165`. Our prior `live-eye01` run was locked at `2167`! True optical defocus requires `focus ≈ 2120` (`sharp - 45`, `def2`) or `2085` (`sharp - 80`, `def3`).
2. **Sharp optical zoom above LED Nyquist STILL produces strong moiré:**
   - Measured center pitch & in-tile `4–60 px` bandpass moiré RMS (`ZERO`, `gray160`):
     - `z0 SHARP (f=2165, 2.26 px/LED)`: **`1.49%`** mid-band (`1.92 DN`) — curved moiré rings visible.
     - **`z0 DEF2 (f=2120, 2.26 px/LED)`**: **`0.31%`** mid-band (`0.39 DN`) — moiré rings visually gone.
     - `z350 SHARP (f=2842, 3.37 px/LED)`: **`3.53%`** mid-band (`3.37 DN`) — strong interference fringes.
     - **`z350 DEF1 (f=2807, 3.37 px/LED)`**: **`0.47%`** mid-band (`0.49 DN`) — clean vertical seams, faint horizontal row grain.
     - `z600 SHARP (f=3411, 4.81 px/LED)`: **`6.58%`** mid-band (`4.78 DN`) — severe alias bands + `-0.17 / -0.28` sharp black-gap bias!
     - `z600 DEF1 (f=3366, 4.81 px/LED)`: **`2.17%`** mid-band (`1.84 DN`) — `-45` counts at `z600` is not enough defocus yet.
   - **Why:** Physical black gaps between SMD LEDs act like narrow optical slits whose Fourier spectrum extends well past `2×` Nyquist and beats with Bayer RGB demosaicing. Only **optical pre-filtering (true lens defocus)** removes those pre-sensor harmonics before Bayer sampling.
3. **Near vs. Far Agreement (Once Defocused + Dense-Scored):**
   - Across `19` overlapping center seams:
     - `z0_def2` vs `z350_def2`: **`r = +0.876`**, `mean|diff| = 0.0109`
     - `z350_def2` vs `z600_def1`: **`r = +0.851`**, `mean|diff| = 0.0114`
     - `z0_def2` vs `z600_def1`: **`r = +0.841`**, `mean|diff| = 0.0137`
4. **Geometric Emitter-Gap vs. Operator Manual (`sharp` Green channel):**
   - Measuring sub-pixel LED emitter peaks on `ZERO` (`gray160`) and computing `(seam_gap - local_in_tile_pitch) / local_in_tile_pitch`:
     - **`z350 sharp` (`axis=v`, `n=22`)**: **`r = +0.757`**, **`100%` sign agreement** (`mean rel_gap = -0.080`).
     - **`z600 sharp` (`axis=v`, `n=7`)**: **`r = +0.975`**, **`100%` sign agreement** (`mean rel_gap = -0.087`).
     - **`axis=h` limitation:** Vertical row emitter spacing in GP2.6 causes `-0.4` and `+0.5` LED rows across tight horizontal seams to merge into a single peak at `z350/z600`, whereas defocused photometry (`z350 def1` / `3-view def2`) achieves **`95–96%` sign accuracy** on `H`.

---

## 6. Recommended Updated Method & Next Steps

1. **Scorer Upgrade (Software):**
   - Replace narrow 8-strip + `±24` control `EyeScorer` with **Dense Full-Seam Interior Scoring** (`margin = 16` wall px from corners, `step = 2` wall px, linear interior fit `[16..span-16]` for vertical gradient, `use_ctrl = False`) + **Measured Camera Tone LUT** (`black..gray240` → `(g/255)^2.2`) + subtle negative contrast target offset (`~ -0.004..-0.005` or calibrated per wall).
2. **Capture Optics Upgrade:**
   - Measure `auto-focus` per zoom first, then lock **true defocus** (`sharp - 45` to `-60` at `z0`, `sharp - 35` to `-50` at `z350`) instead of near-sharp `2167`.
   - Combine **shifted `z0` views (`center + L + R` overlap averaging)** with **`z350 def1` zoomed sweeps** (`95–96%` sign agreement, `0.017–0.021` RMSE).
   - Capture one **`z350 sharp` Green frame** as a **vertical-seam geometric guard/prior** (`100%` sign agreement on `V`) so photometry cannot invert vertical seams or create spurious `ld`/`rd` gradients.
   - *(Single camera is sufficient; a 2nd simultaneous camera is unnecessary given `r = +0.88` near/far agreement and `0.31%` mid-band moiré at `z0 DEF2`.)*
3. **Immediate Next Step:**
   - Run **1 interactive dry/live step-by-step walkthrough pass** printing predicted corrections side-by-side against `operator-baseline-suggestion.json` before committing to full-wall updates.
