# ATTN: MILO 2 — Visual Moiré & Optical Sampling Comparison

All 6 panels below are 15-frame motion-free (`mot = 0.0000`) averaged captures of the **same central wall region** (`seam 215`, vertical at `wall x = 1728, y = 480`) with HELIOS seams zeroed (`gray160`, processor `brightness = 75`, camera `exposure = 4`, `iris = 5`, `gain = 0`).

**Honest conclusion from inspecting the images directly:** Optical zoom above LED-pixel Nyquist alone (`3.37–4.81 cam px / LED`) **did NOT eliminate moiré** when sharply focused. In fact, `z350 SHARP` (`3.53%`) and `z600 SHARP` (`6.58%`) show **stronger** mid-band moiré interference waves than `z0 SHARP` (`1.49%`), because physical black gaps between SMD LEDs create sharp high-frequency harmonics far past `2×` Nyquist that beat against Bayer RGB filtering and demosaicing.  
**True optical defocus** (`z0 DEF2 = 0.31%`, `z350 DEF1 = 0.47%`) is what actually suppresses those interference waves before sampling, while keeping the true seam brightness jump intact.

---

## Measured Sampling & In-Tile Moiré RMS

Measured in a clean `300×300` camera-pixel patch inside a single LED tile (`40` wall px left of `seam 215`):

| Capture | Camera Focus | Resolution (`px/LED`) | Tile Mean (DN) | High-Freq `0–2 px` RMS | Mid-Band `4–60 px` Moiré RMS |
| --- | --- | --- | ---: | ---: | ---: |
| `z0 SHARP` | `f = 2165` | `2.26 × 2.25` | `128.5` | `2.38 DN` | `1.92 DN` (**`1.49%`**) |
| **`z0 DEF2`** | `f = 2120` | `2.26 × 2.25` | `126.7` | `0.19 DN` | **`0.39 DN` (`0.31%`)** |
| `z350 SHARP` | `f = 2842` | `3.37 × 3.35` | `95.5` | `51.30 DN` | `3.37 DN` (`3.53%`) |
| **`z350 DEF1`** | `f = 2807` | `3.37 × 3.35` | `103.8` | `3.31 DN` | **`0.49 DN` (`0.47%`)** |
| `z600 SHARP` | `f = 3411` | `4.81 × 4.79` | `72.7` | `57.03 DN` | `4.78 DN` (`6.58%`) |
| `z600 DEF1` | `f = 3366` | `4.81 × 4.79` | `85.0` | `5.17 DN` | `1.84 DN` (`2.17%`) |

*(Note: at `z600`, `-45` focus counts from sharp (`f=3366`) was not deep enough defocus yet — a faint curved horizontal interference band is still visible in the contrast-stretched panels below. Also note that `z0` autofocus settled at `2165`, meaning the `2167` lock in `live-eye01` was effectively dead-sharp rather than defocused.)*

---

## Full-Frame Comparison (Top: `z0`, Middle: `z350`, Bottom: `z600` — Left: `SHARP`, Right: `DEF`)

### True Brightness
![Full-frame overview at true brightness](docs/moire/moire_full_grid.png)

### Contrast-Stretched (`median ± 25 DN → 0..255`, exposes faint waves & vignetting)
![Full-frame overview contrast-stretched +-25 DN](docs/moire/moire_full_stretched.png)

---

## Native 1:1 Pixel Crops (`600×600` camera pixels around `seam 215`, zero resizing)

### True Brightness (1:1 Native Pixels)
![Native 1:1 600x600 crops at true brightness](docs/moire/moire_1to1_crops.png)

### Contrast-Stretched (`median ± 25 DN → 0..255`, 1:1 Native Pixels)
![Native 1:1 600x600 crops contrast-stretched +-25 DN](docs/moire/moire_1to1_stretched.png)
