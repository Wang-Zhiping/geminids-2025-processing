# The sky pipeline, step by step

[← Home](index.md) · next: [Meteors](meteors.md) · [Landscape and compositing](landscape.md)

What each step does, why it is there, and what was measured. Scripts are in `pipeline/` unless noted.
Everything is 32-bit float and linear until the stretch at the very end.

**Contents**

1. [The data and the basic idea](#1-the-data-and-the-basic-idea)
2. [Developing a RAW frame](#2-developing-a-raw-frame)
3. [Hot pixels](#3-hot-pixels)
4. [Vignetting: a flat from the night sky itself](#4-vignetting-a-flat-from-the-night-sky-itself)
5. [Geometry: the camera model](#5-geometry-the-camera-model)
6. [Lens calibration from the stars](#6-lens-calibration-from-the-stars)
7. [Alignment: one rotation per frame](#7-alignment-one-rotation-per-frame)
8. [Residual registration for the 16 mm lens](#8-residual-registration-for-the-16-mm-lens)
9. [Sky masks](#9-sky-masks)
10. [Per-frame background, then the stack](#10-per-frame-background-then-the-stack)
11. [Star colour calibration](#11-star-colour-calibration)
12. [Background extraction](#12-background-extraction)
13. [Blue rings around stars: Richardson–Lucy](#13-blue-rings-around-stars-richardsonlucy)
14. [Hα from the modified camera](#14-hα-from-the-modified-camera)
15. [Star reduction and the second background pass](#15-star-reduction-and-the-second-background-pass)
16. [Stretch and export](#16-stretch-and-export)

---

## 1. The data and the basic idea

Two cameras on fixed tripods, no tracking mount:

| | Sony A7C II | Nikon D600 (Hα-modified) |
|---|---|---|
| Role | wide main view | red nebulae, narrower view |
| Frames | 15 s, 16 mm f/2.8, continuous | continuous |
| Stack used here | segment A, 22:51–01:34, 602 frames | View 2, 02:42–04:04 |

On a fixed tripod the stars move and the ground does not. So sky and ground are **two separate problems**: the sky is
registered on the stars and stacked; the ground is stacked without any registration ([landscape page](landscape.md)).
Meteors appear in single frames only and are rejected by the sky stack — they are extracted separately
([meteor page](meteors.md)) and come back as their own layer.

The reference time of the Sony picture is 23:02 (Pleiades and Orion both in the frame). Every frame is resampled to where
the stars were at that moment.

## 2. Developing a RAW frame

`sky_stack.py: develop()` — the same code is used for sky frames and meteor frames, so both have identical colour.

1. Read the Bayer mosaic (CFA) as float32, subtract the black level per channel.
2. Replace hot pixels (step 3) — **on the mosaic**, before demosaicing, so a defect cannot bleed into its neighbours.
3. Divide by the flat (step 4) — also on the mosaic, per Bayer channel.
4. Scale to the white level, apply the as-shot white balance.
5. Demosaic with Malvar–He–Cutler (2004) in float32.
6. Camera RGB → linear sRGB with the camera's colour matrix. No clipping, no gamma.

Why not use a RAW converter: converters clip, sharpen, denoise and apply a tone curve. For stacking and for subtracting one
frame from another (meteor extraction) the data must stay linear.

## 3. Hot pixels

- Nikon: a defect map already existed.
- Sony: no dark frames were taken. `sky_stack.py hotmap` takes 60 frames spread over segments with **different pointings**
  and marks a pixel as defective if it is an outlier in at least 90 % of them. A star cannot be at the same sensor pixel in
  all pointings; a hot pixel is.
- Each listed pixel is replaced by the median of its 8 neighbours of the same colour (2 px apart on the mosaic).

## 4. Vignetting: a flat from the night sky itself

No flat frames were taken. `flat_model.py` builds a synthetic flat from the light frames:

1. Take 60 frames spread over the night, at different pointings.
2. For each Bayer channel separately: divide the frame by its own sky median; mask out the ground (sky masks, step 9,
   eroded by 9 px).
3. Take the **median over the frames**. Stars are at a different place in every frame and disappear; sky gradients average out.
4. Fit a smooth radial model to that median:

   `log V(r) = a·r² + b·r⁴ + c·r⁶  (+ a tilted plane)`

   with `r` = distance from the image centre / half diagonal. The tilted plane absorbs what is left of the sky gradient and
   is **thrown away**; only the radial part becomes the flat.
5. Every frame's mosaic is divided by `V`.

Why a model and not the median image itself: the median still contains noise, faint star residue and a bit of gradient. A
three-parameter radial curve cannot contain any of that.

Measured (brightness in the extreme corner relative to the centre):

| | R | G | B |
|---|---|---|---|
| Nikon D600 | 30 % | 31 % | 31 % |
| Sony 16 mm f/2.8 | 30 % | 30 % | 31 % |

A first attempt for the Sony — vignetting from the brightness of the same stars at different places in the frame — was too
loose (rms 0.38 in log) to serve as a flat. It is still used for one thing: scaling Sony meteors onto the Nikon picture
(`sony_vignette.py`), with a large photometry aperture so that off-axis coma is not mistaken for vignetting.

## 5. Geometry: the camera model

`meteor_composite.py: to_vec() / to_pix()`. A pixel is turned into a direction in space and back:

```
pixel (x, y)  →  xd = (x − cx)/f,  yd = (y − cy)/f            normalised, distorted
              →  xu = xd / (1 + k1·r² + k2·r⁴)                undistort (8 fixed-point iterations)
              →  unit vector (xu, yu, 1)/|…|                  direction in the camera frame
```

- `f` = focal length in pixels, `(cx, cy)` = image centre (the principal point is fixed there),
  `k1, k2` = radial distortion.
- The sky is far away, so the only thing that changes between two frames on one tripod is a **3-D rotation** `R`.
  No translation, no scale, no homography with eight free parameters — three numbers per frame.

Working with unit vectors instead of pixels has a practical consequence: the angle between two stars is the same in every
frame, whatever the rotation. That is what makes the star matching below work across large rotations and re-pointing.

## 6. Lens calibration from the stars

`calibrate_lens.py`. No calibration target; the stars are the target.

Two frames of one tripod segment are related by a pure rotation. With a wrong focal length or distortion, **no rotation can
map one star field onto the other everywhere** — the centre fits and the corners do not. So: take many pairs of frames (short
and long time separations), and fit one shared `(f, k1, k2)` plus one rotation per pair, minimising the star position
errors (robust loss, four stages with shrinking match tolerance 25 → 3 px).

Built-in check: the rotation rate of the sky that comes out of the fit must be the sidereal rate, 15.041 °/h.

| | f (half-size px) | k1 | k2 | median error | sidereal check |
|---|---|---|---|---|---|
| Nikon | 2963.5 | −0.0442 | +0.0052 | 0.16 px | 15.05 °/h ✔ |
| Sony 16 mm, self-calibration | 1612.6 | −0.0933 | +0.0253 | 1.24 px | 24.0 °/h ✘ |
| Sony 16 mm, refined on the Nikon stars | 1613.0 | −0.0951 | +0.0302 | 1.17 px (p90 2.3) | — |

The Sony self-calibration **fails its own check** (24 °/h instead of 15): with a 16 mm lens the distortion and the rotation
are too easy to trade against each other. It was used only as a starting point. The lens was then refined against the
Nikon, whose calibration is good: each Sony frame is matched to the Nikon reference frame by star triangles (each camera
with its own lens model) and the Sony parameters are adjusted (`sony_to_nikon.py`). What is still left is handled in step 8.

## 7. Alignment: one rotation per frame

**Finding stars** (`find_stars`): high-pass the half-size luminance (minus a Gaussian of σ 6), smooth slightly, take local
maxima above 6 σ of the noise, refine each to sub-pixel with a 5×5 centroid. The 500 brightest are kept.

**Matching two frames** (`match_rotation`):

1. Convert the 160 brightest stars of each frame to unit vectors.
2. Build triangles: each star with pairs of its 6 nearest neighbours. The feature of a triangle is its three
   **angular** side lengths, sorted.
3. Triangles with the same side lengths (tolerance 1.5 px) are candidate matches. Each candidate gives a rotation by the
   Kabsch algorithm (SVD on the three vector pairs).
4. Keep the rotation under which the most stars land on a star of the other frame (within 2.5 px); at least 8 are required.
5. Refine with all matched stars, three rounds with a tightening tolerance.

**Chaining.** Keyframes at most 25 frames apart are matched to each other and chained into a camera→sky rotation for each
keyframe. Every other frame is matched to its nearest keyframe: `R_frame = R_key · R_rel`. Frames where the match fails
get the neighbour's rotation plus the sidereal rotation for the time difference; error 0.02–0.18°.

**Resampling** (`_warp_one`): for each pixel of the reference canvas, compute the direction on the sky, rotate it into the
frame, project to a pixel. The mapping is smooth, so it is computed on a 16 px grid and interpolated; the frame is then
resampled **once**, with Lanczos-4. Ground pixels are set to NaN (sky mask), so the stack ignores them.

## 8. Residual registration for the 16 mm lens

The first Sony stack was smeared. Frames an hour from the reference were off by **20–80 px**, worst at the left edge: a chain
of several hundred rotations drifts, and the lens model of a 16 mm lens is not good enough in the corners.

Fix (`sky_stack.py refimage` + `warp --refine`):

1. A reference image: the median of 5 already-warped frames next to the reference time (their mutual shifts are < 1 px).
2. For every frame: warp it, compare it with the reference in 384 px tiles by **phase correlation** of the star field
   (high-passed, square root), giving a shift per tile.
3. Fit a smooth degree-5 polynomial shift field in canvas coordinates, with outlier tiles rejected; three iterations.
4. Compose the field **into the mapping**, so the frame is still resampled only once.

Result on frames 70 min from the reference: median residual 0.5–0.8 px, 90th percentile 1.6–1.8 px. About one minute per frame.

![single frame vs stack](images/01_single_vs_stack.jpg)
![single frame vs stack, detail](images/01b_single_vs_stack_zoom.jpg)

## 9. Sky masks

`sky_masks.py`. Within one tripod segment the camera does not move, so the **median of frames spread over the segment** keeps
the ground sharp and removes the stars. On that median: a smooth-sky / textured-ground model gives a coarse horizon, a
dynamic-programming path follows the real edge, and a safety margin is taken off the sky. These masks are used for the flat,
for the warp and for normalising frames. (They are *not* the mask used to cut out the mountains for the final picture — that
one needs to be much more accurate, see [Cutting out the mountains](matting.md).)

## 10. Per-frame background, then the stack

**Why a background per frame.** During 2 h 40 min the sky brightness and its gradient change (the sky rotates over the
light-pollution dome, the Moon rises). If frames with different gradients are averaged, σ-clipping sees the difference as
outliers and the result is patchy.

`sky_stack.py bgfit --deg 2`: each warped frame is binned 16×, median-filtered (removes stars), and a degree-2 polynomial
in canvas coordinates is fitted to it, with bright boxes rejected iteratively (2 σ above, 4 σ below — so the Milky Way does
not pull the fit up). At stack time each frame's own polynomial is subtracted and its mean level kept.

**The stack** (`sky_stack.py stack`), per pixel:

1. Normalise every frame to the middle frame: scale by the ratio of the sky scatter (MAD), then offset to the same median.
2. Winsorized σ-clipping: start from median and MAD; three rounds of clamping values to ±1.5 σ and recomputing mean and σ;
   then reject everything beyond **k = 3 σ**.
3. Weighted mean of what is left, weight = 1 / (noise × scale)², accumulated in float64.

Meteors, aircraft and satellites are present in one or a few of ~535 frames at a given pixel and are rejected here.
The result: 602 frames, 535 per pixel on average.

## 11. Star colour calibration

`star_color.py` — a light version of photometric colour calibration, without a catalogue. Aperture photometry of several
thousand field stars; per-channel gains chosen so that the **median star is white**. Sony: 7919 stars, gains R 1.458, G 1,
B 0.821. The same gains are stored and applied to the meteor layers and the landscape of that camera.

Why the median star and not the background: the background is light pollution and airglow, whose colour is unknown. The
average field star is a reasonable white reference.

## 12. Background extraction

`bg_extract.py`. What is left of light pollution and airglow is modelled as a smooth surface per channel and subtracted:
the image is divided into a grid, each box is represented by the median of a star-removed, binned image, boxes brighter than
the surface are rejected iteratively (they contain the Milky Way or nebulae), and a polynomial surface is fitted to the rest.

Degrees 2, 3 and 4 were run. Degree 4 is the flattest and became the final version. Degree 2 is gentler on large nebulae
but leaves a large-scale red sky glow, which showed up when compared with an Hα survey.

![before / after background extraction](images/02_background.jpg)

## 13. Blue rings around stars: Richardson–Lucy

`star_ca_fix.py`. This step exists because of a measured problem, on the Nikon stack (~14 000 stars).

**The problem.** Every star had a yellow core and a blue ring. Once stretched, the core clips to white and the blue ring is
what the eye sees: all stars look blue.

**The cause, measured.**

- Chromatic aberration of the lens: blue is focused less sharply than green. Star PSF σ: R 1.12 px, G 0.97 px, **B 1.56 px**.
  Only 43 % of the blue light is within 2 px of the centre, against 86 % for green.
- The colour calibration of step 11 used a 7×7 px aperture, which misses blue's wide wing. Measured with a large aperture,
  the median star was still B/G 1.21, R/G 1.13.

**What was tried.**

| Method | Result |
|---|---|
| Linear (Wiener) deconvolution of R and B | rejected: rainbow rings around saturated stars |
| Per-pixel colour transfer from the star core | rejected in nebulae and around bright stars: colour blotches |
| **Richardson–Lucy re-focus of R and B to green's PSF, 10 iterations** | kept |

**Why Richardson–Lucy.** The goal is not to sharpen the picture but to make the three channels **equally sharp**: R and B are
deconvolved only by the *difference* between their PSF and green's. RL is multiplicative and keeps values non-negative, so
it does not ring into negative values around bright stars the way a linear filter does, and ten iterations are few enough
not to amplify noise visibly.

After RL, a second pass gives each star one colour from core to edge (the star's luminance profile times its own colour,
saturated cores down-weighted; nothing changes outside star footprints), and the colour calibration is redone with a large
aperture (r < 7 px).

**Result.** Blue fraction in the ring 41 % → 13 %. Median star B/G and R/G = 1.00. Background, nebulae and luminance unchanged.

## 14. Hα from the modified camera

`ha_transfer.py`. The Nikon has its infrared-cut filter replaced and records the Hα line (656 nm); the Sony is stock and
barely does. The Nikon's Hα is transferred onto the wide Sony picture:

1. **Hα excess** in the Nikon stack: `Hα = R − c·G`, with `c = 0.966` the R/G ratio of stars (the continuum). Stars are
   filled from their surroundings; a residual red horizon gradient is removed with a σ-clipped degree-3 surface.
2. **Geometry**: mapped through the sky onto the Sony canvas. The two star chains differ by ~20 px on the Sony grid; a
   smooth quadratic shift field measured by phase correlation (512 px tiles) brings it to ~1 px.
3. **Scale**: `k = 0.350`, the flux ratio of the same stars in the two cameras.
4. `Sony_R += gain · w · k · Hα`, with `w` the Nikon coverage feathered over 300 px. Gains ×1 (physical), ×2 and ×3 were
   delivered; **×2 was chosen** for the final picture.

The result was checked against two public Hα surveys (Finkbeiner 2003; SHASSA) — for validation only, no survey data is in
the picture. Shapes and positions of the bright nebulae agree (log correlation 0.80 after calibration); details below 0.5°
are weaker than in the surveys, and the background extraction keeps only about 12 % of the large-scale Hα.

![Hα blend](images/03_halpha.jpg)
![compared with Finkbeiner](images/07_halpha_vs_finkbeiner.jpg)

## 15. Star reduction and the second background pass

**Star reduction** (`star_reduce.py`), on the stretched picture: background = two 5×5 median passes (removes stars, keeps
nebulae); stars = image − background; the star part is grey-eroded (each star loses about 1 px of radius) and dimmed to 0.8;
only the star part is changed.

**Version 1.2** (`research/final_layers/sky_fix.py`) fixes what was still visible in the stretched picture:

1. Background model, automatic: remove stars with a median filter, medians of 96 px boxes, iteratively reject boxes above
   the smooth surface, normalised convolution of the rest → subtract per channel, add back one neutral level.
2. Large-scale colour cast (orange toward the horizon, green/blue at the edges) removed separately; the Hα layer is used as
   a mask so red nebulae are left alone.
3. One stronger star reduction (radius −2 px, brightness ×0.6, only real stars above 5 σ), star colour saturation to 60 %.
   Two passes produced worm-like texture in the background, so it stays at one.

![star reduction](images/04_star_reduce_zoom.jpg)
![version 1 vs 1.2](images/04b_v1_vs_v12.jpg)

## 16. Stretch and export

`export_look.py`. One stretch for all layers of a view:

- black point = 5th percentile per channel (neutral sky),
- one common span for all channels (99.8th percentile) — a common span keeps star colours,
- `asinh(30·x) / asinh(30)`.

Delivered as jpg, 16-bit TIFF (sRGB, for Photoshop) and 32-bit float TIFF (linear light, values above 1 kept). The 32-bit
file stores **sRGB-decoded** values: Photoshop and Preview treat float TIFFs as linear and apply the display gamma
themselves; storing the stretched values directly made the sky grey and amplified background unevenness about 2.6×.

Continue with [Meteors](meteors.md) and [Landscape and compositing](landscape.md).
