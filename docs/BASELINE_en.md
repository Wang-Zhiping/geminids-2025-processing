# Baseline pipeline (sky + meteors, one fixed-tripod view)

This is the standard order. Every new view or camera (e.g. Sony) goes through the same steps; deviations are
run as extra variants, never instead of the baseline.

| # | Step | Script | Notes |
|---|------|--------|-------|
| 1 | Sky masks per fixed segment | `sky_masks.py --flat ... --thr 0.04 [--dp-from N]` | flat-corrected medians; check `check_*.jpg` |
| 2 | Warp frames onto the canvas | `sky_stack.py warp` | Lanczos4, calibrated lens (f, k1, k2) |
| 3 | Per-frame gradient fit | `sky_stack.py bgfit --deg 2` | stored in each frame json |
| 4 | Stack | `sky_stack.py stack --frame-bg` | winsorized sigma clip k=3, weights 1/(noise·scale)² |
| 5 | Star colour calibration | `star_color.py --sky ...` | median star white (small aperture) |
| 6 | Background flattening | `bg_extract.py --degree 2 3 4` | d4 = flattest ("BEST"), d2 = gentle |
| 7 | **Star de-blue** | `star_ca_fix.py --img ... --gains-out starfix_extra_gains.json` | RL re-focus of R/B to G's PSF (10 it) → per-star colour (field stars only) → large-aperture recal |
| 8 | Meteor pieces | `meteor_layer.py extract` | difference to median of registered neighbours |
| 9 | Meteor layer | `meteor_layer.py compose --gains ... --variants --clean` | `_clean_colorfix` = default |
| 10 | Meteors to the same calibration | multiply by `starfix_extra_gains.json` | |
| 11 | **Preview-look 32-bit export** | `export_look.py --sky ... [--meteors ... --meteor-gain 3 --extra-gains ...] --jpg` | black point 5th pct per channel, common span (99.8 pct), asinh(30x)/asinh(30); values > 1 kept |

## Why step 7 exists (measured, Nikon D600 View 1)
- Lens chromatic aberration: star PSF sigma R 1.12, G 0.97, B 1.56 px; only 43 % of blue light is within
  r < 2 px (green 86 %), so every star has a yellow core and a blue ring.
- `star_color.py`'s 7x7 aperture misses blue's wing and puts green's slight dark ring into its background,
  leaving the median star B/G 1.23, R/G 1.12 when measured with a large aperture.
- Result after step 7: blue in the ring 41 % → 13 %, median star B/G and R/G 1.00, background, nebulae and
  luminance unchanged. Linear (Wiener) deconvolution was rejected: rainbow rings around saturated stars.
  A per-pixel colour transfer was rejected in nebulae and around bright stars: colour blotches.

## Outputs (per view)
`meteor_work/output/<view>/` holds **only the final versions** (user's rule); all variants, comparisons and
previews go to `meteor_work/output_archive/<view>/`. Final files:
- `FINAL_sky_starfix+meteors_x3_LOOK_f32.tif` — what the previews look like, for Photoshop.
- `sky_flat_d4_BEST_starfix_LOOK_f32.tif` — sky only, same look.
- `sky_flat_d4_BEST_starfix_linear_f32.tif`, `meteors_clean_colorfix_BEST_starfix_linear_f32.tif` — linear layers.
- `colour_calibration.json` — star_color gains × starfix extra gains, `*_LOOK_f32.json`.

## Adding a second camera's meteors (Sony A7C II onto the Nikon canvas)

| step | script | notes |
|---|---|---|
| S1 align per focal group | `meteor_composite.py --focal-range a b --pixel-um 5.12` | 16 / 16.7 / 16.8 mm groups; streaks + star lists cached |
| S2 lens | `calibrate_lens.py` | weak for the 16 mm Sony (sidereal check fails); only a starting point |
| S3 sky match | `sony_to_nikon.py --per-frame` | every meteor frame matched to the Nikon reference frame by angular triangles (each camera its own lens), Sony lens refined on the Nikon stars; 16.7/16.8 mm seeded from the refined 16 mm lens scaled by focal length |
| S4 extract | `meteor_layer.py extract --cross cross_R.json` | Sony frame - median of registered neighbours, resampled onto the Nikon canvas (separate src/dst intrinsics) |
| S5 brightness | `sony_flux_match.py --ap 20 26 34` + `sony_vignette.py` | star flux per second on the same canvas pixels -> per-setting (ISO, exposure) scale + Sony vignetting (luminance curve, large aperture so off-axis coma is not mistaken for vignetting) |
| S6 merge | `sony_meteor_merge.py --clock-offset 3508 --pair-calibrate --drop WZP09649 WZP09696 WZP09675 WZP09438` | Nikon clock = Sony clock + 3508 s; meteors seen by both cameras kept once (Nikon); those pairs give the final meteor colour/brightness correction (meteor line spectra differ from starlight: G x1.94, R x1.42, B x0.96) |
| S7 export | `export_look.py --meteors nikon+sony` | as before |

## Delivery format (output/ folders)

Stretched (LOOK) images are delivered as:
- `X_16bit_PS版.tif`: uint16, clip [0,1], embedded sRGB ICC. Same look as the JPG in any viewer; layer 6 + 4 with Linear Dodge = 7.
- `X_32bit完整版.tif`: float32, **sRGB-decoded (linear light)** LOOK values, >1 kept. Photoshop / macOS Preview treat float TIFF as linear and gamma-encode on display; storing the already-stretched values directly made the sky look grey and amplified background unevenness ~2.6x.
- `X.jpg`: full-size q95. Preview composites are JPG only.

## Sony A7C II sky stack (its own view, 16 mm field)

Same `sky_stack.py` warp / bgfit / stack as the Nikon; only the inputs differ. All night frames are 16 mm f/2.8
(16.8 mm after 03:09); both long segments are single fixed pointings (keyframe-to-keyframe rate 14–15 °/h).

| step | command | notes |
|---|---|---|
| P1 masks | `sky_masks.py --segments WZP08959:WZP09126 WZP09128:WZP09184 WZP09235:WZP09278 WZP09358:WZP09982 WZP00588:WZP01300 --thr 0.04` | → `claude_sony/sky/masks` |
| P2 hot pixels | `sky_stack.py hotmap --segments (same) --n 60` | Sony has no dark library; defects = outliers in ≥ 90 % of frames at several pointings |
| P3 flat | `flat_model.py --masks masks16` (16 mm segments only) | star-based `vignette.json` is too loose (rms 0.38 in log) to serve as a flat |
| P4 warp | `sky_stack.py warp --work claude_sony/composite_16mm --lens .../cross_R.json --exp 15 --segments WZP09358:WZP09982 --ref <middle keyframe> --hot --flat --exclude sony_meteors.txt` | keyframes every ≤ 25 frames already in `geometry.npz`; lens = the one refined on the Nikon stars |
| P5–P11 | as Nikon steps 3–11 | |

Notes: the ARW has a zero-padded border (raw 7168×5120, data 7040×4688 from the top-left), so the half-size
geometry (3584×2560, cx 1791.5) and the full-size warp share the same top-left origin. Sony frame names have no
underscore (`WZP09358`); the name patterns in `sky_stack.py --exclude` and `flat_model.py` accept both.
Segment B (16.8 mm) uses `claude_sony/composite_16p8mm` and is usable to about 05:20 (dawn).

## Two-camera blend: Nikon H-alpha onto the wide Sony sky (`ha_transfer.py`)

The Nikon is H-alpha modified, the Sony is stock. The Sony stack gives the wide field; the Nikon's H-alpha excess
(R − c·G, c = star continuum ≈ 0.97, stars filled from their surroundings, residual red horizon gradient removed
by a sigma-clipped degree-3 surface) is mapped through the sky onto the Sony canvas and added to the Sony R:
`Sony_R += gain · w · k · Ha` (k = Nikon→Sony star-flux ratio in G, w = Nikon coverage minus a 150 px edge, 300 px
smoothstep). The two star chains differ by ~20 px on the Sony grid (lens models); a smooth quadratic shift field
measured by phase correlation of the stars (512 px tiles, 2 iterations) brings it to ~1 px.
Nikon View 2 covers ~57 % of Sony segment A. Versions: ×1, ×2, ×3, all with the Sony original's LOOK
(`export_look.py --look-from`) so they are comparable; delivered with `deliver_look.py`.
Run: `claude_sony/sky/run_sony_sky.sh`, then `claude_sony/sky/post_sony_ha.sh`.

**Sony 16 mm needs `warp --refine`.** The first Sony A stack (v1, `sony_A_2251-0134_*`) is smeared: the Sony star
chain and the 16 mm lens model leave 20–80 px between a frame and the reference an hour apart (worst at the left
edge). `sky_stack.py refimage` makes a reference G image from 5 warped frames next to the reference; `warp
--refine REF.npy` then measures every frame's residual shift on the stars (384 px tiles, phase correlation), fits a
degree-5 field in canvas coordinates (3 iterations) and composes it into the maps (one resampling only).
Measured on frames 70 min from the reference: median 0.5–0.8 px, p90 1.6–1.8 px left. ~1 min per frame.
