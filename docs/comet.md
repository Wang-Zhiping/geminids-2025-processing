# A comet on a tracking mount: C/2023 A3 over Turkey

This page describes a second project in the same repository, a different kind of night: comet C/2023 A3 (Tsuchinshan–ATLAS) on 19 October 2024 near Antalya, Sony A7C II on a small equatorial mount, 35 mm f/1.4 and 50 mm f/1.8, a 93 % moon behind the camera. The result is one upright picture with the stars, the comet, the sky glow and the ground on separate layers. Scripts are in `research/comet_turkey/`; they are written for this night (paths and frame names are arguments or constants at the top) and are meant as a pattern, as `landscape/` is. It is **not** the Geminids pipeline run on new data: most of the code is new, and section 9 lists what is shared.

![Final picture](images/21_comet_final.jpg)

## 1. Data

| | Frames | Exposure | Local time |
|---|---|---|---|
| 35 mm, continuous | 35 used (33 × 10 s, 2 × 5 s, ISO 800) | 5 min 40 s | 20:17:31 – 20:30:43 |
| 50 mm, continuous | 94 × 5–10 s, ISO 1600 | 11 min 40 s | 20:34:14 – 20:48:45 |
| ground (from the 50 mm frames) | 54, frames with a person in the scene left out | 8 min 20 s | 20:34 – 20:42 |

The comet set behind the ridge at about 20:57. The sun was 30° below the horizon; the moon (93 %, waning) stood 11–13° high in the east-north-east and lit the ground and the sky. No dark frames, no flats, no separate ground exposure.

What each layer of the final picture is made of: **stars** from the 50 mm frames; **comet** from the 35 mm frames, resampled to the 50 mm view and placed where the comet stood at 20:42; **ground** from the 50 mm frames. The comet is therefore shown about 20 minutes later than it was photographed; its motion against the stars in that time (about 3 arcmin) is applied.

## 2. Three alignments of the same frames

`stack_tracked.py`. On a tracking mount the stars stay nearly fixed in the frame, the ground drifts and the comet moves slowly against the stars. Each frame is developed as in the sky pipeline (hot pixels, demosaic, camera → linear sRGB), normalised in exposure, and its degree-2 sky background is replaced by that of the reference frame. Then the same frames are stacked three times, each a noise-weighted σ-clipped mean in linear float:

| Stack | Aligned on | What moves and is rejected or blurred |
|---|---|---|
| stars | star lists (similarity transform) | comet smears slightly, ground streaks |
| comet | stars, plus the comet's motion from a two-body ephemeris through the plate solution (`comet_ephem.py`, `pipeline/solve_sky.py`) | stars become short trails and are clipped |
| ground | ORB features on the ground strip | stars and comet streak |

![Two alignments](images/23_comet_alignments.jpg)

The ephemeris is computed offline from osculating elements; the absolute position is off by about 10 arcmin against the plate-solved frame, which does not matter because only the motion relative to the stars (about 9 arcmin/h) is used.

*Vignetting.* `flat_tracked.py` builds a synthetic flat from the night frames (radial polynomial per Bayer channel and a small-scale dust map). The stacked sky still showed crescents, because the real fall-off is off-centre and elliptical; `ellip_vignette.py` fits that (35 mm: centre about 180 px from the middle, axis ratio about 0.82).

## 3. Layers

`comet_layers_psd.py`, after the pattern of `landscape/final_meteor_layers.py`.

- **Stars without the comet**: the star stack minus the comet stack's smooth part.
- **Comet on black** (Linear Dodge): comet stack minus the star-free sky. With the display stretch $$f$$, the layer stored is $$f(S + C) - f(S)$$, so that sky + layer reproduces the stretched sum exactly.
- **Dust / ion split**: each comet pixel is written as a non-negative sum of the dust colour (measured on the inner coma) and a fixed blue colour. This is a colour decomposition, not a measurement of the plasma tail.
- **Sky glow** (moonlight and horizon) as its own layer, so its strength can be chosen in Photoshop.
- **Ground**, cut out, with alpha.

![Layers](images/24_comet_layers.jpg)

The stretch is $$f(x) = \operatorname{arcsinh}\big((x + (1 - s)n) / (k n)\big) / \operatorname{arcsinh}\big((t + (1 - s)n) / (k n)\big)$$ with the sky noise $$n$$, $$k = 3$$, $$s = 0.3$$ and the white point $$t$$. 32-bit TIFFs hold sRGB-decoded values (additive layers as decoded differences), 16-bit TIFFs display values.

*35 mm comet in the 50 mm picture.* `combine_35_50.py` resamples one focal length into the other through the two plate solutions. The 50 mm comet stack had a thin place 150–350 px behind the head (peak 0.23 → 0.17, width about 50 px against 65 px at 35 mm; the cause was not established from the data; during the 50 mm series the head stood only about 1–3.5° above the ridge, and the author reports dirt on the front of the lens), so the final picture uses the 35 mm comet: head within 1 px of the 50 mm position, tail axes agreeing along 1600 px.

## 4. Cleaning the star layer

After the comet and the glow are taken out, the star layer should have a flat, neutral background. It did not; four defects were found by eye and removed one at a time, each with a number as acceptance:

| Defect | Script | Check |
|---|---|---|
| grey-yellow right side and corner | `sky_flatten_poly.py` (1/8-scale median background replaced by a robust polynomial; `--neutral` makes the surface grey) | B/R in the affected region 1.37 → 1.41, against 1.43 in clean sky |
| yellow band along the horizon | same script, degree 1, applied to the lower sky | sky layer near the horizon neutral to 0.001–0.004 |
| patch without grain at the lower right | `sky_zone_grain.py` (missing grain taken from open sky at the same height) | grain 0.024 → 0.077 (open sky 0.085) |
| warm grey lobe and a dark strip directly above the ridge | `sky_ridge_flatten.py` (background with the ground masked; only the smooth brightening toward the horizon is kept) | background differences at equal height above the ridge about 10 → under 2 levels of 255 |

The yellow horizon band is not in the camera picture (R/B about 0.7 there; about 7 in the layer), so removing it removes an artefact of the processing, not a real glow.

## 5. Ground cut-out, reviewed by a second agent

`ground_matte_gf.py`, `ground_edge_decontam.py`. A draft mask is snapped to the real edges of the tree and ridge with a guided filter that may only change a band of ±15 px round the old edge. Pixels of the ground layer just inside the edge that are lighter than the solid ground next to them (sky light mixed in) are pulled to that colour; the alpha is not touched. Excess brightness just inside the edge: median 16 → 7 levels of 255.

The cut-out was iterated with a reviewer: a second AI agent that only saw 15 tiles per round (9 of the ridge at 100 %, 6 of the tree crown at 200 %), old and new side by side, and returned a score out of 10 with a list of defects. Ten rounds; the scores went 3 → 7.5 → 8 → 8.5 for the ridge and 9 for the tree. Feather: 3 px on the tree, 5 px elsewhere. It is not perfect: small green remnants between the trees on the ridge and elongated stars at the right edge remain.

## 6. Colour and brightness against the camera

`compare_to_camera.py`. The picture is kept close to the camera's own rendering of one frame. Comet nucleus divided by ground (display values): camera 3.4, final picture 3.6. The comet stands 115 levels above the sky next to it in the final picture and 50 in the single frame; that difference is the stacking.

![One frame and the final picture](images/22_comet_single_vs_final.jpg)

## 7. What is not physical or not verified

- The comet is from the 35 mm frames (20:17–20:31) and is placed at its 20:42 position in the 50 mm view.
- The ground is brightened relative to the sky by the author in Photoshop: ground and upper sky are equally bright in the final picture; in the camera frame the ground is 0.58 of the sky.
- The grain at the lower right of the sky is copied from another part of the sky.
- The ground was not focused separately; it is deconvolved with the motion kernel of the frames used (`ground_restack.py`, `ground_deconv.py`).
- Not verified: the HDR export on an HDR display.
- Final grading (exposure of the ground, strength of the glow, an overall +8 %) is the author's, in Photoshop.

## 8. Driving Photoshop from the agent

The author grades inside the layered PSD, so a corrected layer has to go into the file that is open, without touching the author's own adjustment layers. The agent does this by scripting Photoshop instead of rebuilding the PSD:

```bash
osascript -e 'with timeout of 1800 seconds' \
          -e 'tell application id "com.adobe.Photoshop" to do javascript file "/path/step.jsx"' \
          -e 'end timeout'
```

`step.jsx` is ExtendScript: open the new layer's TIFF, `activeLayer.duplicate(doc, ElementPlacement.PLACEATBEGINNING)`, move it above the layer it replaces, set the blend mode, hide the old layer, then `doc.saveAs(new File(...), PhotoshopSaveOptions, false)` under a **new** name and export a flattened copy for JPG, PNG and HDR. Adjustment layers and layer masks are made through the Action Manager (`executeAction`). The script returns the list of visible layers with their opacities, which the agent reads back to confirm the state.

Rules that came out of mistakes: never `save()` over the author's file; check which document is active by name before acting; after inserting a layer, check that clipping relations (an adjustment layer clipped to the ground) are still as they were — inserting a layer between the two once made the ground disappear from the export; and wait for a save of a 1.5 GB file to finish (several minutes on a USB disk) instead of assuming it hung.

## 9. What is shared with the Geminids pipeline, and what is new

The two projects are in one repository and follow the same rules (linear float until one stretch at the end, numeric checks, layers recombining exactly, new file names instead of overwriting), but they are not one program.

| | Geminids 2025 | Comet 2024 |
|---|---|---|
| Mount | fixed tripod: the sky turns, the ground stands | tracking mount: the stars stand, the ground drifts, the comet moves |
| Registration of the sky | camera model, lens calibration, rotation chain (`pipeline/sky_stack.py warp`) | similarity transform from star lists; plate solution (`pipeline/solve_sky.py`, new) |
| Extra alignment | none | on the comet (ephemeris) and on the ground (ORB) |
| Flat | `pipeline/flat_model.py` | `flat_tracked.py`, `ellip_vignette.py` (same radial model, new code) |
| Layers | sky, meteors, glow, ground | stars, comet (dust / ion), glow, ground |

**Imported unchanged from the Geminids code:** RAW development (`pipeline/sky_stack.develop`: hot pixels, demosaic, camera → linear sRGB), reading the Bayer mosaic (`pipeline/landscape_stack.raw_info`, `read_cfa`), writing 32-bit layer TIFFs (`landscape/f32tiff.py`), and the HDR export (`landscape/export_hdr_heic.py`).

**Reused as a method, written again:** the weighted σ-clipped stack, per-frame background fit before stacking, the vignetting model, the arcsinh stretch and the layer arithmetic $$f(S + C) - f(S)$$, the bright-rim rule of the cut-out ([cut-out page](matting.md)), the agent review of 100 % tiles.

**New for the comet:** `pipeline/solve_sky.py` and everything in `research/comet_turkey/` — 34 Python scripts, of which 5 import from the Geminids code. No file of the Geminids pipeline was changed.
