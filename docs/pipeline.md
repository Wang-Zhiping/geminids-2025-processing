**English** · [中文](zh/pipeline.md)

# The sky pipeline, step by step

[← Home](index.md) · next: [Meteors](meteors.md) · [Landscape and compositing](landscape.md)

This page follows a sequence of fixed-tripod RAW frames until it is one registered, calibrated sky stack. For each
step it says what goes wrong without it, how it is done (with the model written out as equations), the exact settings
as they stand in the code, how the result was checked and with which numbers, what else was tried, and what the step does
not solve. Three findings carry the page: hot pixels, vignetting and lens distortion can be calibrated from the light
frames alone (no darks, no flats, no calibration target); one 3-D rotation per frame plus a two-coefficient radial lens
model registers a 35 mm lens to a median error of 0.16 px, while a 16 mm lens needs an additional measured residual
field to reach 0.5–0.8 px; and the blue appearance of all stars in the Nikon stack comes from a point-spread function
that differs between the colour channels, which a Richardson–Lucy re-focus of R and B to the width of G removes.
Scripts are in `pipeline/` unless noted. All data are 32-bit float and linear until the stretch at the very end.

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
14. [Star reduction and the second background pass](#14-star-reduction-and-the-second-background-pass)
15. [Stretch and export](#15-stretch-and-export)

[Sources](#sources)

---

## 1. The data and the basic idea

Two cameras on fixed tripods, no tracking mount:

| | Nikon D600 (astro-modified) | Sony A7C II |
|---|---|---|
| Lens and settings | 35 mm at f/1.8, ISO 1600, 8 s | 16 mm at f/2.8, ISO 3200, 15 s |
| Role | the picture shown on this site | wider view; extra meteors; the hard case for alignment |
| Sky stack | View 2, 02:42–04:04, 451 frames | segment A, 22:51–01:34, 602 frames |

Both cameras go through the same steps. Numbers are given for whichever camera a step was measured on; the 16 mm Sony is the
harder case for geometry and is used as the example there. More numbers: [Summary](summary.md).

**What goes wrong without it.** On a fixed tripod the stars move and the ground does not. A single registration cannot serve both: a stack
registered on the stars smears the ground, and a stack without registration trails the stars.

**How it is done.** Sky and ground are treated as **two separate problems**: the sky is registered on the stars and stacked; the
ground is stacked without any registration ([landscape page](landscape.md)). Meteors appear in single frames only and are
rejected by the sky stack — they are extracted separately ([meteor page](meteors.md)) and come back as their own layer.
Every frame is resampled to where the stars were at one reference time (for the Sony stack: 23:02).

**Conventions used on this page.**

| Symbol | Meaning |
|---|---|
| $$(x, y)$$ | pixel coordinates, $$x$$ to the right, $$y$$ downward |
| half-size | the $$2\times2$$-binned Bayer mosaic (one pixel per Bayer cell); star finding, lens parameters and sky masks use this grid |
| full-size | the demosaiced frame; the warp and the stack use this grid |
| $$c \in \{R, G, B\}$$ | colour channel |
| MAD | median absolute deviation; $$\hat\sigma = 1.4826\,\mathrm{MAD}$$ is the robust estimate of a Gaussian standard deviation used throughout |
| canvas | the pixel grid of the reference frame (optionally extended), on which all frames are stacked |

## 2. Developing a RAW frame

`sky_stack.py: develop()` — the same code is used for sky frames and meteor frames, so both have identical colour.

**What goes wrong without it.** RAW converters clip, sharpen, denoise and apply a tone curve. Stacking, and subtracting one frame from another
(meteor extraction), require data that are linear in the recorded light.

**How it is done.** Let $$m(x,y)$$ be the raw Bayer value at a site of Bayer channel $$c$$, $$b_c$$ the black level of that
channel, $$w$$ the white level, $$V_c$$ the flat of step 4 and $$a_c$$ the as-shot white-balance multiplier. The mosaic is
calibrated as

$$
m'(x,y) \;=\; \frac{m(x,y) - b_c}{V_c(x,y)}\;\cdot\;\frac{1}{w - \bar b}\;\cdot\;\frac{a_c}{a_G},
$$

where $$\bar b$$ is the mean of the per-channel black levels. The steps, in order:

1. Read the Bayer mosaic (CFA) as float32, subtract the black level per channel.
2. Replace hot pixels (step 3) — **on the mosaic**, before demosaicing, so a defect cannot bleed into its neighbours.
3. Divide by the flat (step 4) — also on the mosaic, per Bayer channel.
4. Scale to the white level, apply the as-shot white balance.
5. Demosaic with the linear 5×5 filters of Malvar, He and Cutler (2004) in float32.
6. Camera RGB → linear sRGB with the camera's colour matrix. No clipping, no gamma.

For step 6, let $$C$$ be the camera's XYZ→camera matrix from the RAW metadata and $$X$$ the standard sRGB→XYZ matrix.
With $$A = CX$$, each row of $$A$$ divided by its sum (so that white stays white), the output is

$$
\begin{pmatrix} R \\ G \\ B \end{pmatrix}_{\mathrm{sRGB,\,linear}} \;=\; A^{-1} \begin{pmatrix} R \\ G \\ B \end{pmatrix}_{\mathrm{camera}} .
$$

A half-size luminance image (the sum of the four sites of each Bayer cell, taken before the hot-pixel and flat corrections)
is returned alongside for star finding.

**Settings used.**

| Parameter | Value | Where |
|---|---|---|
| Black level $$b_c$$, white level $$w$$, white balance $$a_c$$, colour matrix $$C$$ | from the RAW metadata of the first frame | `landscape_stack.py: raw_info()` |
| Demosaicing kernels | 5×5, Malvar–He–Cutler | `sky_stack.py: malvar_rggb()` |
| Bayer pattern | RGGB (asserted) | `sky_stack.py: develop()` |
| Arithmetic | float32 | `develop()` |

**How it was checked.** No separate numerical test of the development step was made; its linearity is a property of the operations
(subtraction, division, linear filters, a 3×3 matrix). Colour accuracy against a reference target: not measured.

**What it does not solve.** Only RGGB sensors are accepted. Saturated pixels are not treated specially: nothing is clipped, so a
saturated star core keeps its (white-balanced) raw values. The black level is the nominal metadata value; no dark frames
were used, so thermal signal is not subtracted.

## 3. Hot pixels

**What goes wrong without it.** A defective pixel sits at the same sensor position in every frame. It does not follow the stars, so after
registration it lands on a different canvas pixel in every frame, and before that it bleeds into its neighbours during
demosaicing.

**How it is done.**

- Nikon: a defect map already existed.
- Sony: no dark frames were taken. `sky_stack.py hotmap` takes 60 frames spread over segments with **different pointings**.
  In each frame and each Bayer plane $$q$$ the residual $$r = q - \mathrm{med}_{3\times3}(q)$$ against the 3×3 median of
  same-colour pixels is formed, with noise $$\hat\sigma_r = 1.4826\,\mathrm{MAD}(r)$$. A pixel is defective if $$r > k\,\hat\sigma_r$$ in at least a fraction $$\phi$$ of the frames. A star cannot be at the same sensor pixel in all
  pointings; a hot pixel is.
- Each listed pixel is replaced by the median of its 8 neighbours of the same colour (2 px apart on the mosaic).

**Settings used.**

| Parameter | Value | Where |
|---|---|---|
| Number of frames | 60 | `sky_stack.py hotmap --n` |
| Threshold $$k$$ | 5 | `landscape_stack.py: hot_map(k=5.0)` |
| Fraction of frames $$\phi$$ | 0.9 (90 %) | `hot_map(frac=0.9)` |
| Replacement | median of 8 same-colour neighbours, offsets of ±2 px | `landscape_stack.py: cosmetic()` |

| | Nikon D600 | Sony A7C II |
|---|---|---|
| Dark frames | none used | none taken |
| Source of the defect map | a map that already existed | `sky_stack.py hotmap`, 60 light frames at several pointings |
| Number of defects found | not recorded in the sources | not recorded in the sources |

**How it was checked.** `hotmap` prints the number of defective pixels and their share in ppm. The value of the Sony run is not
recorded in the sources of this page, so it is not reported here. A share of tens to a few hundred ppm is the plausible range.

**What it does not solve.** Only pixels that are too bright are detected ($$r > k\hat\sigma_r$$, one-sided); dead pixels are not.
Defects that appear only at some temperatures or in fewer than 90 % of the frames are missed and are left to the
σ-clipping of the stack (step 10).

## 4. Vignetting: a flat from the night sky itself

**What goes wrong without it.** A fast wide lens transmits far less light to the corners than to the centre. Uncorrected, each frame carries a
radial brightness pattern that is fixed to the sensor; after registration the pattern is at a different place on the canvas in
every frame, so it neither averages out cleanly nor can it be separated from sky gradients afterwards. No flat frames were taken.

**How it is done.** `flat_model.py` builds a synthetic flat from the light frames:

1. Take 60 frames spread over the night, at different pointings.
2. For each Bayer channel separately: divide the frame by its own sky median; mask out the ground (sky masks, step 9,
   eroded by 9 px).
3. Take the **median over the frames**. Stars are at a different place in every frame and disappear; sky gradients average out.
   The median image $$M_c$$ is smoothed with a 15×15 box filter.
4. Fit a smooth radial model to that median, by linear least squares in the logarithm.
5. Every frame's mosaic is divided by $$V_c$$.

The fitted model for channel $$c$$ is

$$
\ln M_c(x,y) \;=\; \alpha_c\,r^2 + \beta_c\,r^4 + \gamma_c\,r^6 \;+\; p_c\,\frac{x - x_0}{W} + q_c\,\frac{y - y_0}{H} + d_c ,
$$

with $$(x_0, y_0)$$ the image centre, $$W, H$$ the image width and height, and $$r = \sqrt{(x-x_0)^2 + (y-y_0)^2}\,\big/\,\tfrac12\sqrt{W^2+H^2}$$ the distance from the centre in units of the half
diagonal ($$r = 1$$ in the extreme corner). The tilted plane $$(p_c, q_c)$$ and the constant $$d_c$$ absorb what is left of
the sky gradient and the normalisation; they are **thrown away**. Only the radial part becomes the flat:

$$
V_c(r) \;=\; \exp\!\left(\alpha_c\,r^2 + \beta_c\,r^4 + \gamma_c\,r^6\right), \qquad V_c(0) = 1, \qquad V_c(1) = e^{\alpha_c+\beta_c+\gamma_c} .
$$

The script prints $$V_c(1)$$, the corner brightness relative to the centre.

Why a model and not the median image itself: the median still contains noise, faint star residue and a bit of gradient. A
three-parameter radial curve cannot contain any of that.

**Settings used.**

| Parameter | Value | Where |
|---|---|---|
| Number of frames | 60 | `flat_model.py --n` |
| Erosion of the sky mask | 9×9 px (half-size) | `flat_model.py: main()` |
| Smoothing of the median image | 15×15 box, normalised by valid pixels | `main()` |
| Sampling of the fit | every 4th pixel in $$x$$ and in $$y$$ of each Bayer plane | `main()` |
| Radial terms | $$r^2, r^4, r^6$$ | `main()` |
| Sony input | the 16 mm segments only | `flat_model.py --masks masks16` (`docs/BASELINE_en.md`, P3) |

**How it was checked.** Measured brightness in the extreme corner relative to the centre, $$V_c(1)$$:

| | R | G | B |
|---|---|---|---|
| Nikon D600 | 30 % | 31 % | 31 % |
| Sony 16 mm f/2.8 | 30 % | 30 % | 31 % |

Three ways to obtain a flat were considered:

| Approach | Outcome | Used for |
|---|---|---|
| Brightness of the same stars at different places in the frame (Sony, `sony_vignette.py`) | too loose: rms 0.38 in log | only for scaling Sony meteors onto the Nikon picture, with a large photometry aperture so that off-axis coma is not mistaken for vignetting |
| Median over sky-normalised frames, used directly as the flat | not used: still contains noise, faint star residue and gradient (size not measured) | — |
| **Median over sky-normalised frames, radial model fitted to it** | corner brightness 30–31 % in all channels, both cameras | the flat of every frame |

The scatter of the median image about the fitted model was not recorded, so the first and third rows cannot be compared
by one common number.

**What it does not solve.** The model is rotationally symmetric about the image centre; decentred or asymmetric vignetting is not
represented. A sky gradient that is itself radially symmetric about the image centre and survives the median over
pointings cannot be told apart from vignetting. Dust shadows and other small-scale flat-field structure are not corrected.
The residual of the fit was not recorded (not measured).

## 5. Geometry: the camera model

`meteor_composite.py: to_vec() / to_pix()`. A pixel is turned into a direction in space and back.

**What goes wrong without it.** Registration in pixel coordinates (shift, affine, homography) cannot describe the motion of the sky through a
distorting wide-angle lens over hours. A model is needed in which the motion of the sky has few parameters.

**How it is done.** The camera is a pinhole with polynomial radial distortion, the radial part of the model of Brown (1966, 1971).
Let $$f$$ be the focal length in pixels, $$(c_x, c_y)$$ the principal point, and $$k_1, k_2$$ the radial distortion
coefficients. A unit direction $$\mathbf v = (v_x, v_y, v_z)$$ in the camera frame ($$z$$ along the optical axis) is projected
to a pixel (`to_pix`) by

$$
x_u = \frac{v_x}{v_z},\quad y_u = \frac{v_y}{v_z},\qquad \rho^2 = x_u^2 + y_u^2,\qquad D(\rho^2) = 1 + k_1\rho^2 + k_2\rho^4,
$$

$$
x = c_x + f\,x_u\,D(\rho^2),\qquad y = c_y + f\,y_u\,D(\rho^2).
$$

The inverse (`to_vec`) starts from the distorted normalised coordinates $$x_d = (x - c_x)/f$$, $$y_d = (y - c_y)/f$$ and
solves $$x_d = x_u D(\rho^2)$$ by fixed-point iteration:

$$
x_u^{(0)} = x_d,\quad y_u^{(0)} = y_d;\qquad
x_u^{(n+1)} = \frac{x_d}{D\!\left(\rho_n^2\right)},\quad y_u^{(n+1)} = \frac{y_d}{D\!\left(\rho_n^2\right)},\quad \rho_n^2 = \big(x_u^{(n)}\big)^2 + \big(y_u^{(n)}\big)^2 ,
$$

for 8 iterations, followed by normalisation:

$$
\mathbf v = \frac{(x_u,\; y_u,\; 1)}{\sqrt{x_u^2 + y_u^2 + 1}} .
$$

The sky is far away, so the only thing that changes between two frames on one tripod is a **3-D rotation** $$R \in SO(3)$$: a star with direction $$\mathbf v_b$$ in frame $$b$$ has direction $$\mathbf v_a = R_{ab}\,\mathbf v_b$$
in frame $$a$$. No translation, no scale, no homography with eight free parameters — three numbers per frame.

Working with unit vectors instead of pixels has a practical consequence: the angle between two stars, $$\theta_{ij} = \arccos(\mathbf v_i \cdot \mathbf v_j)$$, is the same in every frame, whatever the rotation. That is what
makes the star matching below work across large rotations and re-pointing.

**Settings used.**

| Parameter | Value | Where |
|---|---|---|
| Principal point (half-size) | $$c_x = (W-1)/2$$, $$c_y = (H-1)/2$$, fixed, not fitted | `meteor_composite.py: main()` |
| Initial focal length (half-size px) | $$f_0 = 1000\,F_{\mathrm{mm}} / (2\,p_{\mu\mathrm m})$$, $$F_{\mathrm{mm}}$$ from EXIF | `meteor_composite.py: main()` |
| Pixel pitch $$p_{\mu\mathrm m}$$ | D600 5.967 µm, A7C II 5.12 µm | `meteor_composite.py --pixel-um` |
| Undistortion | 8 fixed-point iterations | `to_vec()` |
| Full-size intrinsics | $$F = 2f$$, $$C_x = 2c_x + 0.5$$, $$C_y = 2c_y + 0.5$$; $$k_1, k_2$$ unchanged (they are in units of the focal length) | `sky_stack.py: _warp_one()` |

**How it was checked.** The model is tested through its use: the residuals of step 6 and the sidereal-rate check there.
The convergence error of the 8-iteration inversion was not measured separately.

**What it does not solve.** Radial terms up to $$\rho^4$$ only; no tangential (decentring) distortion; principal point fixed at the image
centre. For the 35 mm lens this is sufficient (0.16 px median error). For the 16 mm lens it is not (steps 6 and 8).

## 6. Lens calibration from the stars

`calibrate_lens.py`. No calibration target; the stars are the target.

**What goes wrong without it.** The EXIF focal length is nominal and the distortion is unknown. With wrong values the registration fits in the
centre of the frame and fails in the corners.

**How it is done.** Two frames of one tripod segment are related by a pure rotation. With a wrong focal length or distortion, **no
rotation can map one star field onto the other everywhere** — the centre fits and the corners do not. So: take many pairs of
keyframes (short and long time separations), and fit one shared $$(f, k_1, k_2)$$ plus one rotation per pair. Let pair $$p$$ consist of keyframes $$a$$ and $$b$$ with matched star positions $$\mathbf x^{a}_{i}$$ and $$\mathbf x^{b}_{i}$$ (pixels),
let $$\pi$$ be the projection of step 5 and $$\pi^{-1}$$ its inverse. The fit minimises

$$
E(f, k_1, k_2, \{R_p\}) \;=\; \sum_{p}\sum_{i}\;\rho\!\left(\left\lVert\, \pi\!\big(R_p\,\pi^{-1}(\mathbf x^{b}_{i})\big) - \mathbf x^{a}_{i} \right\rVert^2\right),
\qquad \rho(z) = 2\left(\sqrt{1+z} - 1\right),
$$

where $$\rho$$ is the soft-L1 robust loss (residuals in pixels, scale 1 px), each $$R_p$$ is parametrised by a rotation
vector (3 numbers), and $$f$$ is fitted as $$\ln f$$. The fit runs in four stages; in each stage the star matches are
rebuilt with the current lens (nearest neighbour within a tolerance, rotation re-estimated by the Kabsch algorithm) and
the tolerance shrinks from 25 px to 3 px.

**Built-in check.** The rotation vector of pair $$p$$ has length $$\theta_p$$ (the rotation angle). For pairs separated by $$\Delta t_p > 600$$ s the rate

$$
\omega \;=\; \mathrm{median}_p\; \frac{\theta_p}{\Delta t_p}
$$

must equal the sidereal rate, one turn per sidereal day: $$\omega_\star = 15.041$$ °/h. The check is independent of the
quantity minimised: nothing in $$E$$ refers to time.

**Settings used.**

| Parameter | Value | Where |
|---|---|---|
| Stars per keyframe | the 250 brightest | `calibrate_lens.py: main()` |
| Segment break | time gap > 60 s between consecutive frames | `--gap` |
| Minimum keyframes per segment | 4 | `main()` |
| Stage 1: pair separation, tolerance | 3 keyframes, 25 px | `main()`, stage list |
| Stage 2 | 6 keyframes, 12 px | same |
| Stage 3 | each keyframe with the last of its segment (separation capped at 99), 6 px; every second keyframe | same |
| Stage 4 | as stage 3, 3 px | same |
| Minimum matches per pair | 15 | `main()` |
| Loss | `soft_l1`, `f_scale=1.0`, at most 60 function evaluations per stage | `least_squares(...)` |
| Start values | $$f = f_0$$ (step 5), $$k_1 = k_2 = 0$$ | `main()` |

**How it was checked.**

| | f (half-size px) | k1 | k2 | median error | sidereal check |
|---|---|---|---|---|---|
| Nikon | 2963.5 | −0.0442 | +0.0052 | 0.16 px | 15.05 °/h ✔ |
| Sony 16 mm, self-calibration | 1612.6 | −0.0933 | +0.0253 | 1.24 px | 24.0 °/h ✘ |
| Sony 16 mm, refined on the Nikon stars | 1613.0 | −0.0951 | +0.0302 | 1.17 px (p90 2.3) | — |

Focal length before and after the fit (the nominal value is computed from the formula of step 5 with the nominal focal
length and the pixel pitch; it is the start value of the fit):

| | Nominal lens | Pixel pitch | Nominal f (half-size px) | Fitted f (half-size px) |
|---|---|---|---|---|
| Nikon D600 | 35 mm | 5.967 µm | 2932.8 | 2963.5 |
| Sony A7C II | 16 mm | 5.12 µm | 1562.5 | 1612.6 (self-calibration), 1613.0 (refined on the Nikon stars) |

The Sony self-calibration **fails its own check** (24 °/h instead of 15): with a 16 mm lens the distortion and the rotation
are too easy to trade against each other. It was used only as a starting point. The lens was then refined against the
Nikon, whose calibration is good: each Sony frame is matched to the Nikon reference frame by star triangles (each camera
with its own lens model), and the Sony $$(f, k_1, k_2)$$ and one rotation per frame are fitted so that the Nikon star
directions land on the Sony star pixels, with the same soft-L1 loss (`sony_to_nikon.py: refine_lens()`). The sidereal check
does not apply to that fit (rotations between two cameras, not between two times). What is still left is handled in step 8.

**What it does not solve.** A small reprojection error does not prove a correct lens: the Sony self-calibration reached 1.24 px and
was wrong by the measure of the sidereal rate. The check must therefore always be read. The model itself is limited as
stated in step 5. Uncertainties of $$f, k_1, k_2$$ were not estimated (not measured).

## 7. Alignment: one rotation per frame

**What goes wrong without it.** Each frame needs its rotation relative to the reference frame, to sub-pixel accuracy, for several hundred frames,
without a star catalogue and without a first guess when the camera was re-pointed.

**How it is done.**

**Finding stars** (`find_stars`): high-pass the half-size luminance (minus a Gaussian of σ 6), smooth slightly, take local
maxima above 6 σ of the noise, refine each to sub-pixel with a 5×5 centroid. The 500 brightest are kept. With $$s$$ the
smoothed high-pass image and $$(x_0, y_0)$$ a local maximum, the centroid is

$$
\hat x = x_0 + \frac{\sum_{i,j=-2}^{2} i\; s^{+}(x_0+i,\, y_0+j)}{\sum_{i,j=-2}^{2} s^{+}(x_0+i,\, y_0+j)},\qquad s^{+} = \max(s, 0),
$$

and likewise for $$\hat y$$.

**Matching two frames** (`match_rotation`), a triangle-similarity search in the spirit of Groth (1986), but with angular
side lengths so that it is invariant under rotation of the camera:

1. Convert the 160 brightest stars of each frame to unit vectors.
2. Build triangles: each star with pairs of its 6 nearest neighbours. The feature of a triangle is its three
   **angular** side lengths $$\theta_{ij}$$, sorted.
3. Triangles with the same side lengths (tolerance 1.5 px, that is 1.5/$$f$$ rad) are candidate matches. Each candidate gives a
   rotation by the Kabsch algorithm (SVD on the three vector pairs).
4. Keep the rotation under which the most stars land on a star of the other frame (within 2.5 px); at least 8 are required.
5. Refine with all matched stars, three rounds with a tightening tolerance.

The Kabsch (1976) solution for the rotation that best maps vectors $$\mathbf b_i$$ onto $$\mathbf a_i$$ in the least-squares
sense is

$$
H = \sum_i \mathbf a_i\,\mathbf b_i^{\mathsf T} = U\,\Sigma\,V^{\mathsf T},\qquad
R = U\,\mathrm{diag}\!\big(1,\,1,\,\det(UV^{\mathsf T})\big)\,V^{\mathsf T},
$$

so that $$R\,\mathbf b_i \approx \mathbf a_i$$ and $$\det R = +1$$.

**Chaining.** Keyframes at most 25 frames apart are matched to each other and chained into a camera→sky rotation for each
keyframe, $$R_{k+1} = R_k\,R_{k,k+1}$$, starting from the identity. Every other frame is matched to its nearest keyframe:
`R_frame = R_key · R_rel`. If a link of the chain fails, up to 8 earlier chain members are tried as a bridge. In
`sky_stack.py warp` a frame whose match to its keyframe fails is left out of the stack. Where a rotation is needed for a
frame without a solution (meteor frames, `research/meteor_review/newR.py`), the frame gets the nearest solved frame's
rotation plus the sidereal rotation about the celestial pole for the time difference; error 0.02–0.18°.

**Resampling** (`_warp_one`): for each pixel $$\mathbf p$$ of the reference canvas, compute the direction on the sky,
rotate it into the frame, project to a pixel:

$$
\mathbf q(\mathbf p) \;=\; \pi\!\left(R_{\mathrm{frame}}^{\mathsf T}\,R_{\mathrm{ref}}\;\pi^{-1}(\mathbf p)\right),
$$

with $$R_{\mathrm{ref}}$$ the rotation of the reference frame and $$\pi$$ taken with the full-size intrinsics. The mapping is
smooth, so it is computed on a 16 px grid and interpolated bilinearly; the frame is then resampled **once**, with Lanczos-4
(Duchon 1979). Ground pixels are set to NaN (sky mask), so the stack ignores them.

**Settings used.**

| Parameter | Value | Where |
|---|---|---|
| High-pass | Gaussian σ = 6 px (half-size); smoothing σ = 1.0 px | `meteor_composite.py: find_stars()` |
| Detection | local maximum in 7×7 px, above median + 6 $$\hat\sigma$$; 12 px border excluded | `find_stars()` |
| Stars kept | 500 | `find_stars(n=500)` |
| Stars used for matching | 160 | `match_rotation(n_stars=160)` |
| Neighbours per star for triangles | 6 | `_triangles(k=6)` |
| Triangle side tolerance | 1.5 px (1.5/$$f$$ rad) | `match_rotation()` |
| Consensus tolerance; minimum stars | 2.5 px; 8 | `match_rotation(tol_px=2.5)` |
| Maximum candidate triangles tested | 4000 (random subset beyond that) | `match_rotation(max_trials=4000)` |
| Refinement tolerances | 5 px, 2.5 px, 2.5 px | `match_rotation()` |
| Keyframe spacing | 25 frames, plus first and last frame of each segment | `meteor_composite.py --key-step` |
| Segment break | time gap > 60 s | `meteor_composite.py --gap` |
| Mapping grid | 16 px, bilinear upsampling | `sky_stack.py: _warp_one()` |
| Interpolation | Lanczos-4 (`cv2.INTER_LANCZOS4`) | `_warp_one()` |
| Erosion of the sky mask before the warp | 13×13 px (full-size) | `_warp_one()` |

**How it was checked.** Per camera:

| | Nikon D600 + 35 mm | Sony A7C II + 16 mm |
|---|---|---|
| Frames in the stack | 451 (View 2, 02:42–04:04) | 602 (segment A, 22:51–01:34) |
| Exposure selected | 8 s (the most common exposure, the default) | 15 s (`warp --exp 15`) |
| Lens model used for the warp | self-calibration (step 6) | refined on the Nikon stars (step 6) |
| Median star position error of the lens fit | 0.16 px | 1.17 px (p90 2.3 px) |
| Sidereal check of the self-calibration | 15.05 °/h, passed | 24.0 °/h, failed |
| Offset of a frame one hour from the reference, rotations only | not measured | 20–80 px |
| Residual after step 8 | step 8 not needed | median 0.5–0.8 px, p90 1.6–1.8 px |

Nikon: median star position error 0.16 px (step 6). For the Sony segments the keyframe-to-keyframe rotation
rate is 14–15 °/h (`docs/BASELINE_en.md`), which confirms that each long segment is a single fixed pointing. The error of
the sidereal fallback is 0.02–0.18°. The Sony stack registered with rotations alone was not acceptable: see step 8.

**What it does not solve.** The chained rotation accumulates the error of each link; over several hundred frames this drift is visible
with the 16 mm lens. Atmospheric refraction, which changes the apparent star positions with altitude, is not modelled; its
contribution to the residuals was not measured. The interpolation of the mapping from a 16 px grid assumes a smooth mapping;
the interpolation error was not measured.

## 8. Residual registration for the 16 mm lens

**What goes wrong without it.** The first Sony stack was smeared. Frames an hour from the reference were off by **20–80 px**, worst at the left
edge: a chain of several hundred rotations drifts, and the lens model of a 16 mm lens is not good enough in the corners.

**How it is done** (`sky_stack.py refimage` + `warp --refine`):

1. A reference image $$I_{\mathrm{ref}}$$: the median of the G channel of 5 already-warped frames next to the reference time
   (their mutual shifts are < 1 px).
2. For every frame: warp it, compare it with the reference in 384 px tiles by **phase correlation** (Kuglin and Hines 1975) of
   the star field, giving a shift $$(\delta_x, \delta_y)$$ per tile.
3. Fit a smooth degree-5 polynomial shift field in canvas coordinates, with outlier tiles rejected; three iterations.
4. Compose the field **into the mapping**, so the frame is still resampled only once.

In step 2 the star field entering the correlation is $$h(I) = \sqrt{\max\!\big(I - G_{5} * I,\; 0\big)}$$, with $$G_{5}$$ a Gaussian of
σ = 5 px; the square root reduces the weight of the brightest stars. For two tiles $$a$$ (reference) and $$b$$ (frame),
windowed with a Hann window, with Fourier transforms $$\hat a$$ and $$\hat b$$, the shift is the position of the peak of

$$
c(\boldsymbol\delta) \;=\; \mathcal F^{-1}\!\left[\frac{\hat a\;\hat b^{*}}{\left\lVert \hat a\;\hat b^{*} \right\rVert}\right](\boldsymbol\delta),
$$

where the norm is taken per frequency. The shift field is

$$
\delta_x(X, Y) = \sum_{i+j \le 5} a_{ij}\,X^i Y^j,\qquad \delta_y(X, Y) = \sum_{i+j \le 5} b_{ij}\,X^i Y^j,
$$

with $$X, Y \in [-1, 1]$$ the canvas coordinates scaled to the canvas size (21 coefficients per component), fitted by least
squares. The corrected mapping is $$\mathbf q'(\mathbf p) = \mathbf q\big(\mathbf p + \boldsymbol\delta(\mathbf p)\big)$$.

**Settings used.**

| Parameter | Value | Where |
|---|---|---|
| Frames in the reference image | 5 | `sky_stack.py refimage --frames` |
| Channel | G | `_warp_one()`, `cmd_refimage()` |
| Tile size; step | 384 px; 192 px | `refine_maps(tile=384)` |
| Tile accepted if | ≥ 98 % valid pixels in frame and reference; correlation response > 0.03; shift < 96 px in each axis | `refine_maps()` |
| Minimum number of tiles | 10 (otherwise the frame is dropped) | `refine_maps()` |
| Polynomial degree | 5; affine only if fewer than 42 tiles | `refine_maps(deg=5)` |
| Outlier rejection | 6 rounds; keep tiles with residual < max(3 × median residual, 0.7 px) | `refine_maps()` |
| Iterations (measure, fit, compose) | 3 | `refine_maps(iters=3)` |
| Field evaluation | on a 16 px grid, upsampled | `refine_maps()` |

**How it was checked.** Sony segment A, before and after:

| | Rotation chain + lens model only (stack v1) | With the residual field (`warp --refine`) |
|---|---|---|
| Offset between a frame and the reference | 20–80 px for frames an hour away, worst at the left edge | median 0.5–0.8 px, 90th percentile 1.6–1.8 px, on frames 70 min away |
| Appearance of the stack | smeared | stars registered (figures below) |
| Resampling passes per frame | 1 | 1 |
| Extra time per frame | — | about 1 min |

The two rows of offsets were measured at slightly different distances from the reference (one hour, 70 min) and by
different means, so they give the order of the improvement, not an exact ratio. Star width in the corners before and
after: not measured.

![single frame vs stack](images/01_single_vs_stack.jpg)
![single frame vs stack, detail](images/01b_single_vs_stack_zoom.jpg)

**What it does not solve.** A degree-5 polynomial follows only smooth displacement. The stack is registered to the frames near the
reference time, not to a star catalogue. Tiles without enough sky (near the ground mask) do not contribute, so the field
is extrapolated there. The remaining 0.5–0.8 px is larger than the Nikon's 0.16 px.

## 9. Sky masks

`sky_masks.py`.

**What goes wrong without it.** Several steps need to know which pixels are sky: the flat (ground must not enter the median), the warp (ground
must not be stacked as sky) and the per-frame statistics. The mask must be safe — it must not include any ground — but it
need not be pixel-accurate.

**How it is done.** Within one tripod segment the camera does not move, so the **median of frames spread over the segment** keeps
the ground sharp and removes the stars. On that median $$m$$ (half-size, each frame flat-corrected and divided by its own
median): a smooth-sky / textured-ground model gives a coarse horizon, a dynamic-programming path follows the real edge, and
a safety margin is taken off the sky.

1. *Coarse ground.* A large-scale sky model $$\bar m$$ is the median filter of $$m$$ (61 px window on an image reduced to
   600 px width), re-estimated twice with ground pixels filled in. The relative deviation is $$d = m/\bar m - 1$$ and its
   local texture $$t$$ is the standard deviation of $$d$$ in 5×5 windows. A pixel is ground if $$\lvert d\rvert > \tau$$ or $$t > \mathrm{median}(t) + 8\,\hat\sigma_t$$, and if it belongs to a connected region that
   touches the bottom edge.
2. *Edge following.* In a band of ±30 rows around the coarse horizon, one row per column is chosen by dynamic programming:
   the path maximises the edge strength (gradient magnitude of the smoothed logarithm of $$m$$) with a penalty proportional
   to the row jump between neighbouring columns, jumps limited to 8 rows.
3. *Margin.* The sky is every pixel more than a margin above the path.

These masks are used for the flat, for the warp and for normalising frames. (They are *not* the mask used to cut out the
mountains for the final picture — that one needs to be much more accurate, see [Cutting out the mountains](matting.md).)

**Settings used.**

| Parameter | Value | Where |
|---|---|---|
| Frames per segment | 15 | `sky_masks.py --n` |
| Deviation threshold $$\tau$$ | 0.04 (default 0.06) | `--thr 0.04` (`docs/BASELINE_en.md`) |
| Sky model | median filter, 61 px at 600 px image width | `ground_ridge()` |
| Edge band; maximum jump | ±30 rows; 8 rows | `refine_ridge(band=30, jump=8)` |
| Safety margin | 4 px (half-size) | `--margin` |
| Faint distant ridges | optional second path below a given row | `--dp-from N` |
| Further erosion by the users of the mask | 9×9 px half-size (flat), 13×13 px full-size (warp) | `flat_model.py`, `sky_stack.py` |

**How it was checked.** The check is the overlay image `check_*.jpg` that the script writes for every segment: the mask must not
include any ground. No numerical error of the skyline was measured for these masks.

**What it does not solve.** The mask is conservative by construction: a strip of real sky above the ridge is lost to the margin and
the erosions. Hazy, distant ridges that are only slightly darker than the sky are not found by the coarse model and need
`--dp-from`. Objects that move during the segment are removed by the median and therefore not masked.

## 10. Per-frame background, then the stack

**What goes wrong without it.** During 2 h 40 min the sky brightness and its gradient change (the sky rotates over the light-pollution dome,
the Moon rises). If frames with different gradients are averaged, σ-clipping sees the difference as outliers and the result
is patchy.

**How it is done: the background of each frame** (`sky_stack.py bgfit --deg 2`). Each warped frame is binned 16× and median-filtered
(removes stars), and a degree-2 polynomial in canvas coordinates is fitted to it:

$$
B_{i,c}(X, Y) \;=\; \sum_{j+k \le 2} \beta^{(i,c)}_{jk}\,X^j Y^k ,
$$

for frame $$i$$ and channel $$c$$, with $$X, Y \in [-1, 1]$$ the canvas coordinates (6 coefficients). Bright boxes are
rejected iteratively on the luminance: with residual $$r$$ and $$\hat\sigma_r$$ its robust scatter over the kept boxes, a box is
kept if $$-4\,\hat\sigma_r < r < 2\,\hat\sigma_r$$ — asymmetric, so the Milky Way does not pull the fit up. At stack time each
frame's own polynomial is subtracted and its level kept:

$$
I'_{i,c}(\mathbf p) \;=\; I_{i,c}(\mathbf p) - \big(B_{i,c}(\mathbf p) - \ell_{i,c}\big),
$$

where $$\ell_{i,c}$$ is the median of $$B_{i,c}$$ over the kept boxes.

**How it is done: the stack** (`sky_stack.py stack`), per pixel and channel (the channel index is dropped below), in three stages.

*Stage 1, normalisation.* Every frame is normalised to the middle frame $$\mathrm{ref}$$ of the sequence: scaled by the ratio
of the sky scatter, then offset to the same median. With $$\mu_i$$ the sky median and $$s_i$$ the sky scatter
($$1.4826\,\mathrm{MAD}$$) of frame $$i$$, both measured on its sky pixels at warp time,

$$
g_i = \frac{s_{\mathrm{ref}}}{s_i},\qquad o_i = \mu_{\mathrm{ref}} - g_i\,\mu_i,\qquad x_i = g_i\,I'_i + o_i .
$$

*Stage 2, winsorised σ-clipping.* Start from $$m = \mathrm{median}_i(x_i)$$ and $$\sigma = 1.4826\,\mathrm{MAD}_i(x_i)$$.
Three rounds of clamping values to ±1.5 σ and recomputing mean and σ:

$$
\tilde x_i = \min\!\big(\max(x_i,\; m - 1.5\,\sigma),\; m + 1.5\,\sigma\big),\qquad
m \leftarrow \mathrm{mean}_i(\tilde x_i),\qquad \sigma \leftarrow 1.134\;\mathrm{std}_i(\tilde x_i).
$$

The factor 1.134 compensates for the reduction of the standard deviation by the clamping. Then everything beyond
**k = 3 σ** is rejected: the kept set is $$K = \{\, i : \lvert x_i - m\rvert \le k\,\sigma \,\}$$.

*Stage 3, weighted mean* of what is left, accumulated in float64:

$$
\bar x \;=\; \frac{\sum_{i \in K} w_i\,x_i}{\sum_{i \in K} w_i},\qquad w_i = \frac{1}{(n_i\,g_i)^2},
$$

where $$n_i$$ is the pixel noise of frame $$i$$: $$1.4826\,\mathrm{MAD}$$ of the frame minus its Gaussian blur of σ = 2 px,
measured in the central half of the frame. The product $$n_i g_i$$ is the noise of the frame after normalisation, so $$w_i$$ is an inverse-variance weight (weight = 1 / (noise × scale)²). The weights are normalised to mean 1.

Meteors, aircraft and satellites are present in one or a few of ~535 frames at a given pixel and are rejected in stage 2.

**Settings used.**

| Parameter | Value | Where |
|---|---|---|
| Binning; star removal | 16× mean; 5×5 median | `sky_stack.py: _bgfit_one()` |
| Polynomial degree | 2 | `bgfit --deg 2` |
| Box rejection | keep $$-4\hat\sigma_r < r < 2\hat\sigma_r$$; at most 10 iterations | `_bgfit_one()` |
| Per-frame background at stack time | on | `stack --frame-bg` |
| Winsorisation | 3 rounds at ±1.5 σ, factor 1.134 | `cmd_stack()` |
| Rejection threshold $$k$$ | 3 | `stack --k` (default 3.0) |
| Minimum frames per pixel | 3 (fewer → NaN) | `stack --min-frames` |
| Frame statistics $$\mu_i, s_i$$ | every 4th sky pixel of the warped frame | `_warp_one()` |
| Noise $$n_i$$ | high-pass with Gaussian σ = 2 px, central half | `_warp_one()` |
| Frames excluded beforehand | names listed in the exclude file (trails, meteors, tests) | `warp --exclude` |

| Way of combining the frames | What it does to a meteor or aircraft trail | What it does to changing gradients |
|---|---|---|
| Plain mean (not run; stated from the definition of the mean) | the trail stays, diluted | averaged into the result |
| σ-clipped mean without a background per frame | rejected | differences between frames are seen as outliers: patchy result (observed; not measured as a number) |
| **Background per frame, then winsorised σ-clipping and weighted mean** | rejected | removed frame by frame before the rejection |

**How it was checked.** The Sony stack: 602 frames, 535 per pixel on average. The stack also writes the frame-count map
(`*_frames_per_pixel_u16.tif`), which shows where few frames contribute. The gain in signal-to-noise ratio over a single
frame was not measured as a number; the images below show it.

**What it does not solve.** A degree-2 polynomial per frame removes only the large-scale gradient of that frame; what all frames have in
common remains and is handled in step 12. The polynomial fit can also remove real large-scale sky structure of the size of the
frame. Pixels near the edge of the canvas are covered by fewer frames and are noisier. σ-clipping removes outliers present in
a small fraction of the frames; anything present at the same sky position in most frames is kept.

## 11. Star colour calibration

`star_color.py` — a light version of photometric colour calibration, without a catalogue.

**What goes wrong without it.** After development the colour balance is the camera's as-shot white balance, which has no defined relation to
the sky. The sky background cannot serve as a white reference: it is light pollution and airglow, whose colour is unknown.

**How it is done.** Aperture photometry of several thousand field stars; per-channel gains chosen so that the **median star is
white**. The average field star is a reasonable white reference. For star $$s$$ and channel $$c$$ the flux is

$$
F_{s,c} \;=\; \sum_{\mathbf p \in A_s} I_c(\mathbf p) \;-\; N_A\,\overline{I_c}\big\rvert_{\mathrm{ring}_s},
$$

with $$A_s$$ the 7×7 px aperture centred on the star ($$N_A = 49$$ pixels) and the background taken as the mean over the
ring between the 7×7 and the 13×13 px squares. Stars with a non-positive flux in any channel are dropped. The gains are

$$
g_R = \left[\mathrm{median}_s\,\frac{F_{s,R}}{F_{s,G}}\right]^{-1},\qquad g_G = 1,\qquad
g_B = \left[\mathrm{median}_s\,\frac{F_{s,B}}{F_{s,G}}\right]^{-1},
$$

and the calibrated image is $$I_c \leftarrow g_c\,I_c$$. The same gains are stored (`*_star_color.json`) and applied to the
meteor layers and the landscape of that camera.

**Settings used.**

| Parameter | Value | Where |
|---|---|---|
| Star detection | local maxima (9×9 px) of the luminance minus its Gaussian blur (σ = 8 px), above the 99.5th percentile | `star_color.py: star_gains()` |
| Saturation exclusion | within 15×15 px of any pixel above 0.9 × the image maximum | `star_gains()` |
| Maximum number of stars | 8000 (random subset, fixed seed) | `star_gains(max_stars=8000)` |
| Aperture; background ring | 7×7 px; 13×13 px minus 7×7 px, mean | `star_gains()` |

**How it was checked.**

| | Sony A7C II stack | Nikon D600 stack |
|---|---|---|
| Stars measured | 7919 | not recorded in the sources (step 13 mentions ~14 000 stars for its own measurement) |
| Gains R / G / B | 1.458 / 1 / 0.821 | not recorded in the sources |
| Median star with the 7×7 px aperture, after this step | R/G = B/G = 1 by construction | R/G = B/G = 1 by construction |
| Median star with a large aperture, after this step | not measured | B/G 1.21, R/G 1.13 |
| Median star with a large aperture, after step 13 | step 13 not documented for the Sony | B/G 1.00, R/G 1.00 |

Sony: 7919 stars, gains R 1.458, G 1, B 0.821. By construction the median star then has $$F_R/F_G = F_B/F_G = 1$$ in this aperture. An independent comparison with catalogue colours was not made.

**What it does not solve.** The 7×7 px aperture is correct only if the three channels have the same point-spread function. On the Nikon
they do not, and the aperture misses the wide wing of blue: measured with a large aperture, the median star was still
B/G 1.21, R/G 1.13 after this step. Step 13 corrects this and recalibrates with a large aperture. "Median field star is
white" is an assumption about the stellar population in the field, not a measurement; extinction and reddening near the
horizon are not modelled.

## 12. Background extraction

`bg_extract.py`.

**What goes wrong without it.** After stacking, the picture still contains the light pollution and airglow that all frames have in common: a
smooth, coloured surface that is brighter toward the horizon. A stretch would amplify it more than the faint structures
of interest.

**How it is done.** The background is modelled as a smooth surface per channel and subtracted: the image is divided into a grid,
each box is represented by the median of a star-removed, binned image, boxes brighter than the surface are rejected
iteratively (they contain the Milky Way or nebulae), and a polynomial surface is fitted to the rest:

$$
B_c(X, Y) \;=\; \sum_{j+k \le d} \beta^{(c)}_{jk}\,X^j Y^k,\qquad X, Y \in [-1, 1],
$$

with $$d$$ the degree ($$(d+1)(d+2)/2$$ coefficients: 6, 10 and 15 for $$d$$ = 2, 3 and 4). The rejection is done on the
mean of the three channels: with residual $$r$$ of a box and $$\hat\sigma_r$$ the robust scatter over the kept boxes, a box
is kept if $$-4\,\hat\sigma_r < r < k\,\hat\sigma_r$$. The coefficients are then fitted per channel to the kept boxes by
least squares. The output is

$$
I'_c(\mathbf p) \;=\; I_c(\mathbf p) - B_c(\mathbf p) + \ell,
$$

with one neutral level $$\ell$$ for all channels, the median of $$B_G$$. The background therefore becomes neutral grey.

**Settings used.**

| Parameter | Value | Where |
|---|---|---|
| Binning; star removal | 8× (area mean); 5×5 median | `bg_extract.py: fit_background(bin_=8)` |
| Grid | 32 boxes across, rows in proportion to the image height | `--grid 32` |
| Box used if | ≥ 90 % valid pixels | `fit_background()` |
| Upper rejection threshold $$k$$; lower | 2.0; 4 | `--k 2.0`; `fit_background()` |
| Iterations | at most 10 | `fit_background()` |
| Degree $$d$$ | 2, 3 and 4 run; 4 delivered | `--degree 2 3 4` |

| Degree | Coefficients per channel | Outcome | Status |
|---|---|---|---|
| 2 | 6 | gentler on large nebulae; leaves a large-scale red sky glow | not used |
| 3 | 10 | run as an intermediate variant; no separate finding recorded | not used |
| 4 | 15 | flattest | final version |

**How it was checked.** Degrees 2, 3 and 4 were run. For each degree the script writes a stretched preview, the background-model
image (`*_bgmodel_d<deg>.jpg`) and an overlay of the used and rejected boxes (`*_samples_d<deg>.jpg`). Degree 4 is the
flattest and became the final version. Degree 2 is gentler on large nebulae but leaves a large-scale red sky glow, so it was not used. The residual
background unevenness after each degree was not measured as a number.

![before / after background extraction](images/02_background.jpg)

**What it does not solve.** A polynomial surface cannot distinguish a smooth gradient from a faint extended nebula of the same scale:
the higher the degree, the greater the risk that real structure is subtracted. The check is that the background-model image
must not show the Milky Way or nebulae. Setting the background to one neutral level removes any real colour of the sky
background.

## 13. Blue rings around stars: Richardson–Lucy

`star_ca_fix.py`. This step exists because of a measured problem, on the Nikon stack (~14 000 stars).

**What was seen.** Every star had a yellow core and a blue ring. Once stretched, the core clips to white and the blue ring is
what the eye sees: all stars look blue.

**The cause, measured.**

- Chromatic aberration of the lens: blue is focused less sharply than green. Star PSF σ: R 1.12 px, G 0.97 px, **B 1.56 px**.
  Only 43 % of the blue light is within 2 px of the centre, against 86 % for green.
- The colour calibration of step 11 used a 7×7 px aperture, which misses blue's wide wing. Measured with a large aperture,
  the median star was still B/G 1.21, R/G 1.13 (value in `star_ca_fix.py`; the baseline log of View 1 records 1.23 and 1.12).

The PSF widths are the σ of a Gaussian per channel, $$\sigma_R, \sigma_G, \sigma_B$$, over the stars of the stack; they enter
the code as constants (`--psf 1.12 0.97 1.56`). The script that measured them is not part of `pipeline/`, so the fitting
procedure (window, weighting, selection of stars) is not documented here; the same holds for the enclosed-light fractions.

**What was tried.**

| Approach | Outcome |
|---|---|
| Linear (Wiener) deconvolution of R and B | rejected: rainbow rings around saturated stars |
| Per-pixel colour transfer from the star core | rejected in nebulae and around bright stars: colour blotches |
| **Richardson–Lucy re-focus of R and B to green's PSF, 10 iterations** | kept |

**How it is done: re-focus.** The goal is not to sharpen the picture but to make the three channels **equally sharp**: R and B are
deconvolved only by the *difference* between their PSF and green's. If the PSFs are Gaussians, the PSF of channel $$c$$ is
green's PSF convolved with a Gaussian $$K_c$$ of width

$$
\sigma_{K,c} \;=\; \sqrt{\sigma_c^2 - \sigma_G^2}\,,
$$

because the variances of convolved Gaussians add. From the measured values this gives $$\sigma_{K,R} \approx 0.56$$ px and $$\sigma_{K,B} \approx 1.22$$ px (computed from the formula). The observed channel is $$y = K_c * u$$ with $$u$$ the channel
as it would look with green's PSF. The Richardson (1972) – Lucy (1974) iteration for $$u$$ is

$$
u^{(0)} = y,\qquad u^{(n+1)} \;=\; u^{(n)} \cdot \left[\, K_c^{\star} * \frac{y}{K_c * u^{(n)}} \,\right],
$$

where $$*$$ is convolution and $$K_c^{\star}$$ is the mirrored kernel, equal to $$K_c$$ for a symmetric Gaussian. The iteration
is multiplicative and keeps values non-negative, so it does not ring into negative values around bright stars the way a
linear filter does, and ten iterations are few enough not to amplify noise visibly. Because a background-subtracted image has
values around zero, a pedestal $$\epsilon$$ is added before and subtracted after: $$y = \max(I_c, -\epsilon/2) + \epsilon$$.
Green is not changed.

**How it is done: one colour per star.** After RL, a second pass gives each star one colour from core to edge. With $$B_c$$ a
smooth background (8× binned, 5×5 median, upsampled), $$S_c = I_c - B_c$$ the star signal, $$L$$ the mean of $$S_c$$ over
the channels and $$G_\sigma$$ a Gaussian blur,

$$
I'_c \;=\; \mu\,\big(B_c + L\,\rho_c\big) + (1 - \mu)\,I_c,\qquad
\rho_c = \frac{G_\sigma * (w\,S_c)}{G_\sigma * (w\,L)},\qquad w = \frac{1}{1 + (L/t)^2},
$$

where $$\mu \in [0, 1]$$ is a soft mask of star footprints (zero outside stars, and zero around saturated stars and on
nebulae), and $$w$$ down-weights saturated cores. Luminance and star size stay as they are; nothing changes outside star
footprints.

**How it is done: recalibration.** The colour calibration is redone with a large aperture: flux within $$r < 7$$ px minus the median
of the annulus 10 ≤ $$r$$ < 14 px, gains as in step 11, applied about the background level $$\ell_c$$ so that the neutral
background is not changed: $$I_c \leftarrow (I_c - \ell_c)\,g_c + \ell_c$$. These extra gains are written to
`starfix_extra_gains.json` and applied to the meteor layers.

**Settings used.**

| Parameter | Value | Where |
|---|---|---|
| PSF σ (R, G, B) | 1.12, 0.97, 1.56 px | `star_ca_fix.py --psf` |
| RL iterations | 10 | `--rl 10` |
| Pedestal $$\epsilon$$ | 0.02 | `rl_refocus(ped=0.02)` |
| Channel skipped if | $$\sigma_{K,c} < 0.2$$ px | `rl_refocus()` |
| Colour smoothing scale σ | 4 px (12 px where the small kernel sees only saturated core) | `--sigma 4.0` |
| Core weight threshold $$t$$ | 0.25 | `star_colour_fix(sat_t=0.25)` |
| Colour ratio $$\rho_c$$ limited to | 0.2 … 3.0 | `star_colour_fix()` |
| Stars left to RL only | brighter than 400 × the noise (41×41 px around them), and nebulae | `star_colour_fix(bright=400, neb_n=3)` |
| Recalibration aperture; annulus | $$r < 7$$ px; 10–14 px, median | `total_star_colour(ap_r=7, bg=(10, 14))` |

**How it was checked.** Nikon stack, before and after:

| Quantity | Before | After |
|---|---|---|
| Blue fraction in the ring | 41 % | 13 % |
| Median star B/G, large aperture | 1.21 | 1.00 |
| Median star R/G, large aperture | 1.13 | 1.00 |
| Background, nebulae, luminance | — | unchanged |
| PSF σ per channel (R / G / B) | 1.12 / 0.97 / 1.56 px | not re-measured |
| Light within 2 px of the centre (G / B) | 86 % / 43 % | not re-measured |

Blue fraction in the ring 41 % → 13 %. Median star B/G and R/G = 1.00 (large aperture). Background, nebulae
and luminance unchanged.

**What it does not solve.** The PSF is assumed Gaussian and the same over the whole field; a 35 mm lens at f/1.8 has field-dependent
aberrations (coma, lateral colour) that one σ per channel does not describe. The variation of the PSF widths over the field
was not measured for this step. Saturated stars and stars on nebulae do not get the per-star colour pass. The PSF values
were measured on one Nikon stack and are constants in the code; another lens, aperture or focus setting needs new values.

## 14. Star reduction and the second background pass

**What goes wrong without it.** In the stretched picture the many field stars compete with the Milky Way and the nebulae, and some large-scale
unevenness and colour cast of the background, invisible in the linear data, become visible.

**How it is done: star reduction** (`star_reduce.py`), on the stretched picture: background = two 5×5 median passes (removes
stars, keeps nebulae); stars = image − background; the star part is grey-eroded (each star loses about 1 px of radius) and
dimmed to 0.8; only the star part is changed. With $$B_c$$ that background, $$S_c = \max(I_c - B_c, 0)$$, $$\ominus_\rho$$ a grey erosion with a disc of radius $$\rho$$, $$\delta$$ the dimming factor and $$\mu$$ a soft star mask:

$$
I'_c \;=\; I_c - \mu\,\big(S_c - \delta\,(S_c \ominus_\rho)\big) .
$$

The mask $$\mu$$ rises from 0 to 1 where the smoothed star luminance exceeds $$k$$ times the noise of the star image.

**How it is done: version 1.2** (`research/final_layers/sky_fix.py`) fixes what was still visible in the stretched picture:

1. Background model, automatic: remove stars with a median filter, medians of 96 px boxes, iteratively reject boxes above
   the smooth surface, normalised convolution of the rest → subtract per channel, add back one neutral level. With $$v_c$$ the box medians, $$\kappa \in \{0, 1\}$$ the indicator of kept boxes and $$G$$ a Gaussian in units of boxes, the
   surface is $$\;S_c = G * (\kappa\,v_c)\,\big/\,G * \kappa$$.
2. Large-scale colour cast (orange toward the horizon, green/blue at the edges) removed separately; red nebulae are
   masked so they are left alone.
3. One stronger star reduction (radius −2 px, brightness ×0.6, only real stars above 5 σ), star colour saturation to 60 %.
   Two passes produced worm-like texture in the background, so it stays at one.

**Settings used.**

| Parameter | Value | Where |
|---|---|---|
| Star reduction: erosion radius $$\rho$$; dimming $$\delta$$ | 1 px; 0.8 | `star_reduce.py --shrink 1 --dim 0.8` |
| Star mask threshold $$k$$ | 3 | `reduce_stars(k=3.0)` |
| Background of the star split | two 5×5 median passes | `reduce_stars()` |
| v1.2 box size | 96 px | `sky_fix.py: background(box=96)` |
| v1.2 smoothing of the surface | Gaussian σ = 5 boxes | `background(sigma_boxes=5.0)` |
| v1.2 box rejection | above 1.2 $$\hat\sigma$$, 8 iterations | `background(iters=8, k=1.2)` |
| v1.2 neutral level | 0.9 × the median of the surface | `sky_fix.py` |
| v1.2 colour-cast smoothing | Gaussian σ = 70 px on the 4×-reduced image | `sky_fix.py` |
| v1.2 star reduction | $$\rho$$ = 2 px, $$\delta$$ = 0.6, $$k$$ = 5, one pass | command-line arguments; `reduce_stars(k=5.0)` |
| v1.2 star chroma | 60 % | `sky_fix.py` |

Version 1 and version 1.2 side by side:

| | Version 1 | Version 1.2 |
|---|---|---|
| Star radius | −1 px | −2 px |
| Star brightness | ×0.8 | ×0.6 |
| Which stars | above 3 σ of the star image | above 5 σ ("only real stars") |
| Star colour saturation | unchanged | 60 % |
| Second background model on the stretched picture | no | yes (96 px boxes) |
| Large-scale colour cast removed | no | yes |
| Passes of star reduction | 1 | 1 (2 tried: worm-like texture) |

**How it was checked.** The two figures below show the result. Two passes of star reduction were tested and rejected
(worm-like background texture). No numerical measure of star size or background flatness before and after was recorded
(not measured).

![star reduction](images/04_star_reduce_zoom.jpg)
![version 1 vs 1.2](images/04b_v1_vs_v12.jpg)

**What it does not solve.** These steps work on the stretched picture and are therefore not photometric: they are steps of
presentation, not of calibration, and their strength is a matter of taste. A 5×5 median treats any structure smaller than a
few pixels as a star, so very small non-stellar detail is reduced as well. The linear layers of steps 10–13 are delivered
unchanged alongside.

## 15. Stretch and export

`export_look.py`, `deliver_look.py`.

**What goes wrong without it.** Linear sky data span a range far larger than a display can show. A display transform is needed that lifts the faint signal, keeps the background neutral and does not
change star colours. All layers of a view must use the same transform or they cannot be combined.

**How it is done.** One stretch for all layers of a view:

- black point = 5th percentile per channel (neutral sky),
- one common span for all channels (99.8th percentile) — a common span keeps star colours,
- `asinh(30·x) / asinh(30)`.

With $$P_q$$ the $$q$$-th percentile over the valid sky pixels and $$I_c$$ the linear value:

$$
b_c = P_{5}(I_c),\qquad s = \max_{c}\,\big(P_{99.8}(I_c) - b_c\big),\qquad x_c = \max\!\left(\frac{I_c - b_c}{s},\; 0\right),
$$

$$
y_c \;=\; \frac{\operatorname{asinh}(\beta\,x_c)}{\operatorname{asinh}(\beta)},\qquad \beta = 30 .
$$

The inverse hyperbolic sine is linear for $$\beta x \ll 1$$ and logarithmic for $$\beta x \gg 1$$ (Lupton et al. 2004); $$y = 1$$ at $$x = 1$$, and values with $$x > 1$$ (star cores, bright meteors) give $$y > 1$$ and are kept, not clipped.
The black point and span are stored (`*_LOOK_f32.json`) so that another version can be exported with the same transform
(`--look-from`).

Delivered as jpg, 16-bit TIFF (sRGB, for Photoshop) and 32-bit float TIFF (linear light, values above 1 kept). The 32-bit
file stores **sRGB-decoded** values: Photoshop and Preview treat float TIFFs as linear and apply the display gamma
themselves; storing the stretched values directly made the sky grey and amplified background unevenness about 2.6×. The
decoding is the inverse sRGB transfer function (IEC 61966-2-1):

$$
z \;=\;
\begin{cases}
y / 12.92, & y \le 0.04045,\\[4pt]
\left(\dfrac{y + 0.055}{1.055}\right)^{2.4}, & y > 0.04045 .
\end{cases}
$$

**Settings used.**

| Parameter | Value | Where |
|---|---|---|
| Black point | 5th percentile per channel | `export_look.py: look_params()` |
| Span | 99.8th percentile minus black point, maximum over channels | `look_params()` |
| Sampling for the percentiles | every 5th pixel in each axis | `look_params(step=5)` |
| Stretch strength $$\beta$$ | 30 | `apply_look(soft=30.0)` |
| JPEG | full size, quality 95 | `deliver_look.py` |
| 16-bit TIFF | uint16, clipped to [0, 1], embedded sRGB ICC profile | `deliver_look.py` |
| 32-bit TIFF | float32, sRGB-decoded, values > 1 kept | `deliver_look.py: srgb_decode()` |

| What the 32-bit float TIFF stores | How Photoshop and Preview show it |
|---|---|
| the stretched values $$y$$ directly | sky grey; background unevenness amplified about 2.6× |
| **the sRGB-decoded values $$z$$** | as intended (the display gamma re-encodes them) |

**How it was checked.** Storing the stretched values directly in the float TIFF amplified the background unevenness about 2.6× in
Photoshop and made the sky grey; storing sRGB-decoded values removes this. A numerical difference between the three
delivered formats was not measured.

**What it does not solve.** The stretch is a choice of presentation: $$\beta$$, the percentiles and the common span were chosen for
the look, and other values are equally valid. Setting the black point per channel makes the background neutral whatever its
real colour. The 16-bit file and the JPEG clip values above 1; only the 32-bit file keeps them.

Continue with [Meteors](meteors.md) and [Landscape and compositing](landscape.md).

## Sources

- Brown, D. C. (1966). Decentering distortion of lenses. *Photogrammetric Engineering*, 32(3), 444–462.
- Brown, D. C. (1971). Close-range camera calibration. *Photogrammetric Engineering*, 37(8), 855–866.
- Duchon, C. E. (1979). Lanczos filtering in one and two dimensions. *Journal of Applied Meteorology*, 18(8), 1016–1022.
- Groth, E. J. (1986). A pattern-matching algorithm for two-dimensional coordinate lists. *The Astronomical Journal*, 91, 1244–1248.
- IEC 61966-2-1:1999. Multimedia systems and equipment — Colour measurement and management — Part 2-1: Colour management — Default RGB colour space — sRGB. International Electrotechnical Commission.
- Kabsch, W. (1976). A solution for the best rotation to relate two sets of vectors. *Acta Crystallographica Section A*, 32(5), 922–923.
- Kuglin, C. D., & Hines, D. C. (1975). The phase correlation image alignment method. In *Proceedings of the IEEE International Conference on Cybernetics and Society*, 163–165.
- Lucy, L. B. (1974). An iterative technique for the rectification of observed distributions. *The Astronomical Journal*, 79(6), 745–754.
- Lupton, R., Blanton, M. R., Fekete, G., Hogg, D. W., O'Mullane, W., Szalay, A., & Wherry, N. (2004). Preparing red-green-blue images from CCD data. *Publications of the Astronomical Society of the Pacific*, 116(816), 133–137.
- Malvar, H. S., He, L.-W., & Cutler, R. (2004). High-quality linear interpolation for demosaicing of Bayer-patterned color images. In *Proceedings of the IEEE International Conference on Acoustics, Speech, and Signal Processing (ICASSP)*, vol. 3, 485–488.
- Richardson, W. H. (1972). Bayesian-based iterative method of image restoration. *Journal of the Optical Society of America*, 62(1), 55–59.
