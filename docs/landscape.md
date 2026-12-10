**English** · [中文](zh/landscape.md)

# Landscape and compositing

[← Home](index.md) · [Sky pipeline](pipeline.md) · [Meteors](meteors.md)

This page describes how the mountains are stacked, cut out and joined to the sky, and which decisions about the look are made in code and which are left to Photoshop. The ground is averaged on the Bayer mosaic without registration, with winsorised σ-clipping. A smooth-surface model of the sky separates sky from snow; the mask is pulled in and feathered. The composite is an alpha-over of the ground on a sky in which the stars fade toward the horizon, a horizon glow is added and the diffuse sky light is prevented from getting darker toward the ridge. The check that decides whether the cut-out is accepted is numeric: the rim excess along the ridge, which fell from 3–6 levels (of 255) to at most 1 level. The colour grading of sky and ground is done by the author in Photoshop and is not algorithmic. Scripts are in `landscape/` and `pipeline/landscape_stack.py`; they are written for two specific pictures (hard-coded paths and canvas sizes).

Notation used on this page: $$(x, y)$$ are canvas pixel coordinates, $$y$$ increasing downward; lengths are in pixels of the final canvas unless a resolution is named; picture values after the stretch are display-referred in $$[0, 1]$$; $$G_\sigma * f$$ is the convolution of $$f$$ with a Gaussian of standard deviation $$\sigma$$; $$P_q$$ is the $$q$$-th percentile.

## 1. Stacking the ground

`pipeline/landscape_stack.py`.

A single frame of the moonlit ground is noisy and contains things that pass through: stars near the ridge, headlamps, cars, aircraft. On a fixed tripod the ground does not move between frames, so the frames can be combined **without registration and without resampling**; any resampling or demosaicing before the stack would average interpolated values instead of measurements.

Let $$r_n(p)$$ be the raw value of frame $$n = 1 \dots N$$ at mosaic pixel $$p$$, and $$c(p)$$ the Bayer position of $$p$$ (one of four). With the black level $$b_c$$ from the RAW metadata,

$$ x_n(p) = r_n(p) - b_{c(p)} . $$

*Normalisation.* The sky brightness and the moonlight change during a series. For every frame and Bayer position the script measures, on the ground region $$\Omega$$ (rows more than 40 px below a coarse skyline, every 7th sample), the median $$m_{n,c}$$ and the robust scatter $$s_{n,c} = 1.4826 \cdot \operatorname{MAD}$$. With the middle frame $$n_0 = \lfloor N/2 \rfloor$$ as reference, the default mode `addscale` applies a scale and an offset,

$$ \tilde x_n(p) = g_{n,c}\, x_n(p) + o_{n,c}, \qquad g_{n,c} = \frac{s_{n_0,c}}{s_{n,c}}, \qquad o_{n,c} = m_{n_0,c} - g_{n,c}\, m_{n,c} . $$

The mode `mult` (for exposure ramps) uses $$g_{n,c} = m_{n_0,c} / m_{n,c}$$ and $$o_{n,c} = 0$$. Each frame gets one weight from its scatter after normalisation, averaged over the four Bayer positions:

$$ w_n \propto \sigma_n^{-2}, \qquad \sigma_n = \frac{1}{4} \sum_c g_{n,c}\, s_{n,c} , $$

normalised to a mean of 1.

*Rejection and mean.* Per mosaic pixel, in float64: the centre $$\mu$$ starts as the median over the frames and the scatter $$s$$ as $$1.4826 \cdot \operatorname{MAD}$$. Three times, the samples are winsorised to $$[\mu - 1.5 s,\ \mu + 1.5 s]$$, $$\mu$$ is set to the mean and $$s$$ to 1.134 times the standard deviation of the winsorised samples. The samples kept are $$K(p) = \{ n : \lvert \tilde x_n(p) - \mu \rvert \le 3 s \}$$, and the stack is the weighted mean of these:

$$ \bar x(p) = \frac{\sum_{n \in K(p)} w_n\, \tilde x_n(p)}{\sum_{n \in K(p)} w_n} . $$

If no sample is kept the pixel takes $$\mu$$. With fewer than 5 frames the script uses the weighted mean without rejection. This is the same rejection as in the sky stack.

*Hot pixels.* A pixel is listed as hot if it exceeds the median of its 3 × 3 same-colour neighbourhood by more than $$5\sigma$$ ($$\sigma$$ = robust scatter of that residual in the frame) in at least 90 % of up to 60 frames spread over the available folders (`--hot-from` takes frames of other pointings, in which scene detail moves and a defect does not). On the stacked mosaic each listed pixel is replaced by the median of its 8 same-colour neighbours.

*Colour.* Only now, after the stack: division by (white level − mean black level), the as-shot white balance relative to green, demosaicing after Menon et al. (2007) in float64, and the matrix from camera RGB to linear sRGB (from the RAW metadata, rows normalised to a sum of 1). Nothing is clipped. Every pixel of the result is therefore an average of real measurements of that colour at that position.

The script also writes a first cut-out of its own (coarse skyline from texture and a polynomial sky model, refined by dynamic programming along the strongest edge, alpha from a guided filter pulled in by 1.5 px) and the skyline rows `<name>_skyline_rows.npy`. The composites described here use the mask of section 2 instead; `landscape/nikon_own_ground_prep.py` uses the skyline rows only to find the ground for the black point and the white reference.

Settings used:

| Setting | Value | Where set |
|---|---|---|
| Normalisation mode | `addscale` (default) or `mult` | `--norm` |
| Ground region for the statistics | rows > 40 px below the coarse skyline, every 7th sample | `main()`, `gmask` |
| Rows stacked | from 300 px above the highest skyline point to the bottom | `--margin` (default 300) |
| Winsorisation | $$\pm 1.5 s$$, 3 iterations, factor 1.134 | `winsor_mean()` |
| Rejection | $$\lvert \tilde x - \mu \rvert > 3 s$$ | `winsor_mean(k=3.0)` |
| Minimum number of frames for rejection | 5 | `main()` |
| Hot-pixel test | > $$5\sigma$$ in ≥ 90 % of up to 60 frames | `hot_map(k=5.0, frac=0.9)` |
| Pull-in of the script's own alpha | 1.5 px | `--choke` (default 1.5) |

What the rejection changes, compared with the simpler stack that was tried first:

| Ground stack | Script | Registration / resampling | Rejection | Outcome |
|---|---|---|---|---|
| Plain mean of the developed frames | `landscape/simple_mean_ground.py` | none, but demosaiced before the mean | none | passing stars stay as trails in the photo's own sky; rejected samples: 0 % |
| Clipped weighted mean on the mosaic (used) | `pipeline/landscape_stack.py` | none | winsorised, $$3 s$$ | free of star trails; about 1.6 % of the samples rejected in the long Sony series |

The script prints the rejected fraction and stores it as `rejected_pct` in `<name>_info.json`. The noise of either stack, and the gain in resolution from stacking before demosaicing, were not measured.

**Which frames.** The sky stack of the Sony picture is from 22:51–01:34, but the mountains in it are from an earlier segment of the same camera (19:02–19:20): at that time the snow was lit more evenly. The σ-clipped stack of that segment (free of star trails) is used for the mountains. Its colour is mapped onto the plain mean of the same frames by an affine fit $$\mathbf{m} \approx A\,\mathbf{c} + \mathbf{d}$$ (least squares over every 7th pixel in both directions, starting 1000 rows below the top of the stack; $$\mathbf{c}$$ = RGB of the clipped stack, $$\mathbf{m}$$ = RGB of the mean; `landscape/compose_v2.py`). Sky and ground of the picture are therefore from **different times of the same night and the same tripod position**; the mountains are scaled by 1.2 and placed lower on a taller canvas so that the full sky fits above them.

The mountains of the Nikon picture are two stacks of the Nikon itself (21:18–22:52 and 04:28–04:44). `landscape/nikon_own_ground_prep.py` prepares each: it subtracts a black point (0.5th percentile per channel of the ground more than 60 px below the skyline), makes the bright snow neutral (gains from the mean colour of the pixels above the 97th percentile of brightness; the raw colour of the modified camera is purple) and enlarges the stack to the width of the sky picture (6750 px, Lanczos). Both stacks are placed with the same row offset (450), so their relative height is kept. Section 3 of the [cut-out page](matting.md) describes how they are joined.

## 2. Cutting out the mountains

The full method, its parameters and how an AI coding agent was made to do it are on [their own page](matting.md). In short:

Moonlit snow is as bright as the sky, so a brightness threshold cannot separate them, and a cut that stops a few pixels short of the rock leaves a white rim on the mountain when a darker sky is put behind it.

`landscape/sky_segment_clean.py` works on the smoothed log brightness $$\ell$$ at quarter resolution.

1. The top rows of the photo are sky for certain (seed). From there the sky **grows downward** through pixels with a low gradient of $$\ell$$.
2. A smooth surface $$m(x, y)$$, a 2-D polynomial of total degree 3, is fitted to the sky found so far; a pixel counts as sky only if $$\lvert \ell - m \rvert < \tau$$ with $$\tau$$ = 0.05 to 0.07. Snow slopes are smooth too, but they do not lie on the sky's surface — this is what keeps them out.
3. The fit and the growth repeat until the sky grows by less than 0.3 % per round; the model follows the sky down into the valleys.
4. The sky then grows once more, up to the rock: any pixel whose $$\ell$$ is within 0.045 of the sky already found next to it joins the sky. This closes the last 20–30 px.
5. In the composite the mountain mask is pulled in (4 px by default, 7 px in the Nikon picture) and feathered with a Gaussian of $$\sigma$$ = 1.5 px.

![the cut line](images/16_skyline_overlay.jpg)

How it was checked: `landscape/check_rim_brightness.py` measures the rim excess $$E$$ in every 60 px wide strip along the ridge: the brightness of the band up to 5 px inside the edge, minus the brighter of "sky outside" and "mountain further in" ([definition](matting.md#2-how-the-sky-is-found)). More than 2–3 levels (of 255) is a visible white rim.

| State of the cut-out | Largest rim excess (levels of 255) |
|---|---|
| Version with a single mountain stack, before the fixes | 3–6 |
| After the fixes (step 4, stronger pull-in; for two stacks the pull-ins at the seam) | ≤ 1 |

Only these two states were measured; the contribution of each fix on its own was not.

## 3. Joining sky and mountains

`landscape/compose_v3.py`.

A mountain pasted under a star field looks pasted. In a photograph three things happen near the horizon that a background-extracted sky stack no longer shows: the stars get fainter (extinction), the sky gets brighter (light pollution and airglow), and there is no dark strip between sky and ridge. In addition the sky picture ends above the deepest valley, so part of the canvas has no sky data.

Let $$S$$ be the sky picture on the canvas, $$D$$ the stretched ground picture (section 4) and $$\alpha$$ the mountain mask (section 2). The script derives three auxiliary quantities:

- the **star-free sky** $$\bar S$$: at quarter resolution a 15 px median of $$S$$, then the minimum of this and its Gaussian blur ($$\sigma$$ = 8 px, removes the bumps of bright stars), then a Gaussian average ($$\sigma$$ = 30 px) over valid sky only, enlarged to full size;
- the **skyline envelope** $$r(x)$$ from the segmentation, and the **smooth horizon** $$h = G_{500} * r$$, which does not follow every peak;
- the **dark-sky level** $$b$$: the 20th percentile of the brightness of $$\bar S$$ in the upper half of the sky frame.

*Sky where there is no data.* Below the lower edge of the sky frame, in black corners, and (option `DARKFIX`) where the bottom 800 rows of the sky frame hold a foreground silhouette or lit haze (smoothed brightness below 0.62 or above 1.5 times that of the rows above), the sky is replaced by $$\bar S + T$$. $$\bar S$$ is continued downward column by column from the lowest valid rows. $$T$$ is star texture, the high-pass part of $$S$$, borrowed from elsewhere in the same sky: by default from 1800 px to the left; with `STARFILL`, for all rows from 500 px above the lower edge of the sky frame downward, from a band higher up, in which the meteors (`METMASK`) are blanked first so that none is copied. The transition is feathered (valid region eroded by 140 px, Gaussian $$\sigma$$ = 60 px). In the Nikon picture about 500 px of sky in the valley is filled this way.

*1. Stars fade toward the horizon.* With the fading height $$E_s$$ and the maximum strength $$e_{\max}$$,

$$ u(x, y) = \operatorname{clip}\!\left( \frac{y - \left( h(x) - 150 - E_s \right)}{E_s},\ 0,\ 1 \right), \qquad e = e_{\max}\, u^2 , $$

$$ S_1 = (1 - e)\, S + e\, \bar S . $$

The weight $$e$$ starts slowly high up and reaches $$e_{\max}$$ 150 px above the smooth horizon. Because $$\bar S$$ contains no stars, the blend reduces the stars and leaves the smooth sky light as it is. The diffuse light is then dimmed slightly as well, toward the dark-sky level:

$$ S_2 = b + (S_1 - b)\,(1 - \delta\, u^2) . $$

*2. Horizon glow.* A faint glow is added above the ridge: the light pollution and airglow that the background extraction had removed from the sky. With $$d(x, y) = \max\left( h(x) + 200 - y,\ 0 \right)$$, the height above a line 200 px below the smooth horizon,

$$ \gamma(d) = 0.6\, e^{-d / H_s} + 0.4\, e^{-d / (3 H_s)}, \qquad S_3 = S_2 + \eta\, \mathbf{c}_g\, \gamma(d) . $$

The colour $$\mathbf{c}_g$$ is **taken from the ground photo's own sky**: the median over all columns of $$D$$ 200 px above the skyline envelope. The mountains and the air above them therefore belong together. The sum of two exponentials has a long tail and no visible upper edge.

*3. No dark band.* Let $$\Lambda$$ be a heavily smoothed brightness of $$S_3$$ (at 1/8 resolution: 9 px median, Gaussian $$\sigma$$ = 20 px, i.e. 160 px on the canvas). From 1800 px above the smooth horizon downward, the script takes the running maximum down each column and adds the difference back:

$$ R(x, y) = \max_{h(x) - 1800 \,\le\, y' \,\le\, y} \Lambda(x, y'), \qquad S_4 = S_3 + \left[ G * \max(R - \Lambda,\ 0) \right] \hat{\mathbf{c}} , $$

with a Gaussian of $$\sigma$$ = 96 px on the canvas and $$\hat{\mathbf{c}}$$ the colour of $$\bar S$$ just above the ridge, normalised to a mean of 1. Going down toward the ridge, the smooth sky light can now only stay equal or get brighter. Without this (option `MONO`), a dark strip appears between the bottom of the sky picture and the ridge.

*4. Ground over sky.* The composite is the "over" operator of Porter and Duff (1984) with non-premultiplied alpha:

$$ C = \operatorname{clip}\!\left( \alpha\, D' + (1 - \alpha)\, S_4,\ 0,\ 1 \right) . $$

Here $$D'$$ is $$D$$ with one safeguard in the edge band: with $$\varepsilon$$ = 1 where $$0.01 < \alpha < 0.99$$ (widened and blurred by a few pixels) and 0 elsewhere,

$$ D' = (1 - \varepsilon)\, D + \varepsilon\, \min(D,\ S_4) . $$

In the outermost band of the mountain the result is the darker of "ground" and "new sky", so a trace of the photo's own bright sky cannot show as a rim.

*Aerial perspective.* Before the composite, the rock and snow directly below the skyline get a little of the sky colour added: $$D \leftarrow D + \kappa\, \mathbf{c}_h\, e^{-d_r / 300}$$, where $$d_r$$ is the depth in px below the (smoothed) ridge and $$\mathbf{c}_h$$ the colour of $$\bar S$$ 200 px above the skyline. The farthest ridge is thereby slightly lighter and greyer than the foreground.

Settings used: the values of the run of the Nikon picture as recorded in `landscape/README.md` (positional arguments and environment variables of `compose_v3.py`). The earlier version of this page gave the same $$e_{\max}$$, $$E_s$$ and $$H_s$$ for the Sony picture; the complete Sony command is not recorded there.

| Setting | Symbol | Value | Default in the code |
|---|---|---|---|
| Maximum star fading | $$e_{\max}$$ | 0.6 | none (argument 1) |
| Height over which the stars fade | $$E_s$$ | 2600 px | 750 px (argument 14) |
| Dimming of the diffuse light | $$\delta$$ | 0.25 | 0.4 (argument 7) |
| Horizon glow strength | $$\eta$$ | 0.3 | 0 = off (argument 12) |
| Scale height of the glow | $$H_s$$ | 1400 px (40 % of the glow: 4200 px) | 450 px (argument 13) |
| Aerial perspective | $$\kappa$$ | 0.35, decay length 300 px | none (argument 2) |
| Smoothing of the horizon | — | Gaussian, $$\sigma$$ = 500 px | fixed in the code |
| Start of the running maximum | — | 1800 px above the smooth horizon | fixed in the code (`MONO=1`) |
| Mask pull-in | — | 7 px (`EDGE=15`) | 4 px (`EDGE=9`) |
| Mask feather | — | Gaussian, $$\sigma$$ = 1.5 px | fixed in the code |
| Height of filled sky | — | from 500 px above the lower edge of the sky frame (`STARFILL=1`) | off |

Three versions of the compositing script exist; the earlier ones are kept in the repository:

| Version | How sky and ground meet | Outcome |
|---|---|---|
| `landscape/compose_bigmountain.py` | rough ground mask, wide gradient, horizon glow; several brightness and glow variants | superseded; no number recorded |
| `landscape/compose_v2.py` | no cut-out: above the ridge the ground photo's own sky fades into the new sky (band of 250 or 400 px, fade over 300 or 500 px; ground brightness × 0.8, 1.0, 1.3 as a variant sheet) | superseded by the cut-out; no number recorded |
| `landscape/compose_v3.py` (used) | cut-out mask, star fading, horizon glow, running maximum, darker-of-two rule | rim excess ≤ 1 level of 255 |

Within `compose_v3.py`, the effect of each option:

| Option | Without it | With it | Measured |
|---|---|---|---|
| `MONO` | dark strip between the bottom of the sky picture and the ridge | smooth sky light non-decreasing toward the ridge | by eye only |
| `STARFILL` | below the sky frame only the smooth sky and texture from 1800 px to the left | star texture from a band higher up, meteors blanked | by eye only |
| `EDGE` 9 → 15 | mask pulled in 4 px | mask pulled in 7 px | rim excess 3–6 → ≤ 1 level, together with the other fixes of the cut-out |
| `DARKFIX` | foreground silhouette at the bottom of the sky frame stays in the sky | treated as "no data" and filled | by eye only |

The edge was measured with the rim excess (section 2): at most 1 level of 255 after the fix. The absence of a dark band and the appearance of the star fading were judged by eye on 100 % crops; no number was measured for them. The values of $$e_{\max}$$, $$E_s$$, $$\eta$$ and $$H_s$$ are choices of look, not fits to an extinction or sky-brightness measurement.

## 4. Brightness and tone of the mountains

The ground stack is linear and comes from another exposure series than the sky. It needs a stretch, and its brightness relative to the sky must be plausible without a hand-set exposure.

*Stretch.* The ground gets an `asinh` stretch (Lupton et al. 2004) of the same form as the sky. With the linear ground picture $$g$$, its black point $$g_0$$ and $$k$$ = 30,

$$ D = \frac{\operatorname{asinh}\!\left( k\, \max(g - g_0,\ 0) / s \right)}{\operatorname{asinh} k} . $$

The scale $$s$$ is set automatically. Let $$g_\uparrow$$ be the brightness of the ground photo's own sky 150 px above the skyline (median over the columns of the photo smoothed with $$\sigma$$ = 25 px, black point subtracted), and $$t$$ the brightness of the star-free new sky $$\bar S$$ at the same places. Then

$$ s = \frac{k\, g_\uparrow}{\beta\, \sinh\!\left( t\, \operatorname{asinh} k \right)} . $$

For $$\beta = 1$$ this gives $$D(g_\uparrow) = t$$ exactly: the ground photo's own sky just above the ridge comes out as bright as the new sky at the same place, and the mountain keeps the brightness ratio to the sky right above it that it had in the photograph. $$\beta$$ scales the ground on top of this (1.08 in the Nikon picture).

*Tone curve on the mountain.* A power curve on the brightness $$L$$ (mean of R, G, B of $$D$$), fixed by two points measured on the mountain itself (pixels with $$\alpha > 0.99$$): the median $$L_{50}$$ goes to the target `MID`, the 99.7th percentile $$L_{99.7}$$ (the brightest snow) to the target `SNOW`:

$$ \gamma_t = \frac{\ln(\mathrm{SNOW} / \mathrm{MID})}{\ln(L_{99.7} / L_{50})}, \qquad L' = \mathrm{SNOW} \left( \frac{L}{L_{99.7}} \right)^{\gamma_t} , $$

with a soft shoulder above 0.8, $$L' \leftarrow 0.8 + 0.2 \tanh\!\left( (L' - 0.8) / 0.2 \right)$$, and $$D \leftarrow D \cdot L' / L$$, which keeps the colour ratios. The snow stays clearly below white, which leaves room for the meteors and stars to be the brightest things in the picture.

*Floodlit patches.* Warm patches where floodlights hit the cliffs are found at quarter resolution as places that are both brighter than their surroundings (brightness smoothed over $$\sigma$$ = 40 px more than 1.25 times that over $$\sigma$$ = 300 px) and warmer than ordinary rock ((R − B)/L more than 0.05 above the median of the rock), at least 100 px below the skyline. There the picture is pulled back to the brightness and the colour of the surroundings.

*Neutral snow.* The mountain layer of the modified Nikon D600 is neutralised on the bright snow (section 1).

Settings used:

| Setting | Value | Where set |
|---|---|---|
| Stretch constant $$k$$ | 30 | `landscape/compose_v2.py`, `landscape/nikon_own_ground_prep.py` |
| Ground brightness $$\beta$$ | 1.08 (Nikon picture) | `compose_v3.py`, argument 4 |
| Mid-tone target `MID` | 0.085 (Sony picture), 0.088 (Nikon picture) | argument 8 (default 0.10) |
| Snow target `SNOW` | 0.42 (Sony picture), 0.41 (Nikon picture) | argument 9 (default 0 = no tone curve) |
| Shoulder | above 0.8, width 0.2 | fixed in the code |
| Floodlight thresholds | brightness ratio 1.25 (full effect at 1.55); warmth excess 0.05 (full effect at 0.15) | fixed in the code |

The script prints the scale $$s$$, the exponent $$\gamma_t$$ and the area treated as floodlit; these values were not recorded for the delivered pictures. The targets `MID` and `SNOW` were chosen by eye from variants.

## 5. What was decided in Photoshop

The colour grading of the sky was done **by hand in Photoshop** by the author: curves and brightness/contrast layers on top of the sky, the meteor layer in Screen, the glow in Linear Dodge (Add). It is not an algorithm, and no script on this site chooses it.

What the scripts do is measure that grading afterwards, so that a re-run does not need Photoshop. `landscape/ps_adjust_fit.py` takes the delivered layers (plain sky $$P$$, meteor layer $$A$$, glow layer $$Q$$) and the merged result $$F$$ saved from Photoshop:

- On pixels without meteors the net effect of all adjustment layers is a tone curve $$f$$ with $$F = f(P)$$. The script measures it as the mean of $$F$$ in 1024 bins of $$P$$ (bins with more than 20 pixels), made monotone. `landscape/split_sky_meteors.py` measures the same curve per colour channel in 2048 bins.
- The adjustment layer above the meteors, $$T_3$$, is fitted on up to 400 000 meteor pixels as a monotone piecewise-linear curve with 11 knots, using the model $$F = T_3\!\left( \operatorname{clip}\!\left( 1 - (1 - u)(1 - A) + Q,\ 0,\ 1 \right) \right)$$ with $$u = T_3^{-1}(f(P))$$: Screen for the meteors, then Linear Dodge (Add) for the glow, then the top adjustment.

`landscape/py_sky.py` reproduces the Sony sky from the plain layers with these curves; according to `landscape/README.md` the difference from the Photoshop result is small, and the script prints it. The residuals of the fits are printed by the scripts and were not recorded for this page. The look itself was chosen by eye.

The final colour balance between sky and ground is deliberately **not** automated. The scripts deliver neutral, matched layers; how warm the snow or how blue the sky should be is a matter of taste and is set by the author in Photoshop on the layered file. `compose_v3.py` contains an optional grading step (lifted shadows, cool tint); it is switched off (strength 0) in the recorded run. Trying to guess the balance in code produced several rounds of variants and no decision.

## 6. Output

One layered PSD: ground (cut out), ground (complete, hidden), meteor glow, meteors, sky without meteors — see [the layered output](layers.md) for the layer algebra, the recombination check and the file formats. `landscape/make_psd.py` writes the earlier four-layer version (ground, complete ground, processed sky, sky as delivered) together with a JPEG, a 16-bit TIFF and a 32-bit TIFF; `landscape/final_meteor_layers.py` writes the final version into a new folder and never into an existing PSD.

A 10-bit HDR HEIC (BT.2100 PQ) can be written from the finished picture with `landscape/export_hdr_heic.py`. With the encoded picture $$v$$, its luma $$Y = 0.2126 R + 0.7152 G + 0.0722 B$$ and the sRGB decoding $$v_\mathrm{lin}$$ ([formula](layers.md#file-formats)), the script computes

$$ w = \operatorname{clip}\!\left( \frac{Y - 0.6}{0.4},\ 0,\ 1 \right), \qquad v_\mathrm{HDR} = v_\mathrm{lin} \left[ 1 + (H - 1)\,(3 w^2 - 2 w^3) \right] , $$

with the headroom $$H$$ = 4 (default). The picture is unchanged up to 60 % of white; the highlights above — meteor cores, bright stars — are expanded smoothly up to 4× SDR white. The encoding to HEIC is done by a separate compiled tool (`tools/hdr_heic.m`). This is an expansion of the graded picture, not recovered sensor data.

## 7. Limits

- Sky and mountains of the Sony picture are from different hours of the same night. In the Nikon picture the landscape is processed (stacked, cut out, joined), and about 500 px of sky in the valley is filled with star texture borrowed from higher up.
- The cut-out relies on a smooth sky; clouds or branches against the sky break it.
- The mask is computed at quarter resolution; the edge is accurate to about 4 px. The pull-in and the darker-of-two rule cover the rest.
- Star fading, horizon glow and aerial perspective are modelled looks with hand-chosen parameters. They are not derived from measured extinction or sky brightness.
- The star-free sky $$\bar S$$ and the smoothed brightness $$\Lambda$$ pass through an 8-bit median filter before they are blurred; the effect of this quantisation was not measured.
- Not measured: noise of the ground stack, depth of the dark band before and after step 3, residual of the colour mapping between the σ-clipped stack and the mean.
- The scripts in `landscape/` contain the paths, canvas sizes and tone values of these two pictures. For other data they are a pattern, not a tool.

## Sources

- Lupton, R., Blanton, M. R., Fekete, G., Hogg, D. W., O'Mullane, W., Szalay, A., Wherry, N. (2004). Preparing red-green-blue images from CCD data. *Publications of the Astronomical Society of the Pacific*, 116, 133–137.
- Menon, D., Andriani, S., Calvagno, G. (2007). Demosaicing with directional filtering and a posteriori decision. *IEEE Transactions on Image Processing*, 16(1), 132–141.
- Porter, T., Duff, T. (1984). Compositing digital images. *Computer Graphics (Proceedings of SIGGRAPH '84)*, 18(3), 253–259.
- Recommendation ITU-R BT.2100. Image parameter values for high dynamic range television for use in production and international programme exchange.
