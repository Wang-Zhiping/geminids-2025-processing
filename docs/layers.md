**English** · [中文](zh/layers.md)

# Layered output: Photoshop only at the end

[← Home](index.md)

All earlier steps — stacking, cutting out the mountains, joining, applying the grading curves, compositing, splitting into layers, writing the PSD — are done by Python. The result is one layered PSD that opens as shown below; masks, curves or meteor strength can then be fine-tuned in Photoshop. This page states what each layer contains, the arithmetic by which the layers combine to the final picture and how that was checked (difference of the order of $$10^{-7}$$), how the sky under the meteors is obtained without inpainting, how the brightness of each meteor is set (peak brightness span of about 30× mapped onto a designed curve), and how the 16-bit and 32-bit files are stored. The colour grading itself is done by the author in Photoshop; the scripts only reproduce and split it.

![The layered PSD in Photoshop](images/15_psd_layers.png)

| Layer (top to bottom) | Blend mode | Content |
|---|---|---|
| Ground, cut out (transparent) | Normal | the mountains, with their own alpha |
| Ground, complete (spare) | Normal, hidden | for cutting out again by hand |
| Meteor glow, on black | Linear Dodge (Add) | soft halo around the meteors |
| Meteors, on black | Linear Dodge (Add) | the trails themselves |
| Sky without meteors | Normal | sky; stars fade toward the horizon, horizon glow |

| Sky without meteors | Meteors |
|---|---|
| ![sky](images/12_layer_sky.jpg) | ![meteors](images/13_layer_meteors.jpg) |

## How the layers add up

All layers hold display-referred values in $$[0, 1]$$ (after the stretch and the grading curves). Let $$S$$ be the sky without meteors, $$M$$ the meteor layer, $$Q$$ the meteor glow, $$D$$ the ground and $$\alpha$$ its alpha (1 on the mountain, 0 on the sky; not premultiplied). Linear Dodge (Add) adds a layer to what lies below it and clips at white; a Normal layer with alpha is the "over" operator of Porter and Duff (1984). The layer stack of the PSD therefore shows

$$ C_\mathrm{PSD} = \alpha\, D + (1 - \alpha)\, \min\left( 1,\ S + M + Q \right) . $$

`landscape/final_meteor_layers.py` builds the final picture from the same five arrays as

$$ C = \operatorname{clip}\!\left( \alpha\, D + (1 - \alpha)\,(S + M + Q),\ 0,\ 1 \right) . $$

The two agree wherever $$S + M + Q \le 1$$ or $$\alpha \in \{0, 1\}$$. They can differ only where a clipped meteor core crosses the feathered edge of the mountain, by at most $$(1 - \alpha)\,(S + M + Q - 1)$$; this difference was not measured.

The check that the layers recombine to the final picture is the largest absolute difference over all pixels and channels,

$$ \Delta = \max \left\lvert\, \alpha\, D + (1 - \alpha)\,(S + M + Q) - C \,\right\rvert . $$

| Script | What is compared | $$\Delta$$ |
|---|---|---|
| `landscape/export_layers.py` | ground over sky against the composite of `compose_v3.py` | printed; value not recorded |
| `landscape/export_split_layers.py` | sky without meteors + meteors + ground against the composite | printed; value not recorded |
| `landscape/export_split_meteor_glow.py` | sky + two meteor layers + ground against the composite ("all layers vs final: max diff") | of the order of $$10^{-7}$$ (`landscape/README.md`) |
| `landscape/final_meteor_layers.py` | — | no check printed: $$C$$ is computed from the layers by the equation above, so $$\Delta = 0$$ before clipping by construction |

These figures hold for the float arrays. The 16-bit files and the PSD quantise each layer to steps of 1/65535; the recombination error of the 16-bit layers was not measured.

How the layers are made. $$D$$ and $$\alpha$$ come from `landscape/compose_v3.py` ([landscape page](landscape.md)). The compositing is run twice with identical settings, once on the graded sky with the earlier meteors in it ($$S_\mathrm{old}$$) and once on the meteor-free sky ($$S_\mathrm{new}$$). The delivered sky uses the second only where meteors were:

$$ S = (1 - m)\, S_\mathrm{old} + m\, S_\mathrm{new}, \qquad m = G_3 * \operatorname{dilate}_{11}\!\left( z > 0.004 \right) , $$

with $$z$$ the maximum over the earlier meteor layers and channels, an 11 × 11 px dilation and a Gaussian of $$\sigma$$ = 3 px. $$M$$ and $$Q$$ are the newly built meteor and glow layers (see "The brightness curve of the meteors").

## How sky and meteors are kept apart

`landscape/split_sky_meteors.py`.

The sky under the meteors is not inpainted. Sky and meteors are separate stacks in the raw data, so a meteor-free sky exists; what it lacks is the grading that the author applied in Photoshop to the merged picture. Let $$P$$ be the plain meteor-free sky layer and $$F$$ the graded, merged picture with the meteors in it. On pixels without meteors the grading is a tone curve per channel $$c$$, which the script measures: the mean of $$F_c$$ in 2048 bins of $$P_c$$ (only bins with more than 20 pixels), interpolated and made monotone by a running maximum. A smooth local offset takes up what a single curve cannot (layer masks and gradients in the Photoshop file):

$$ \hat F_c = f_c(P_c) + \frac{G_{25} * \left[ w\, (F_c - f_c(P_c)) \right]}{G_{25} * w} , $$

with $$w$$ = 1 on meteor-free pixels and 0 elsewhere. Outside the meteors the graded picture is used as it is; where the meteors were, the plain sky through the curve replaces it, with a feathered edge:

$$ S_\mathrm{sky} = (1 - t)\, F + t\, \hat F, \qquad t = G_3 * \operatorname{dilate}_{7}\!\left( z > 0.004 \right) . $$

One trap is worth recording. Two rules for the meteor zone were tried:

| Rule inside the meteor zone | Outcome |
|---|---|
| the *darker* of the graded picture and the plain sky through the curve, $$\min(F, \hat F)$$ | a dark sleeve around every meteor: the graded picture has a slightly darker band beside many trails, and the minimum kept it |
| the plain sky through the curve, $$\hat F$$, feathered (used) | sleeve gone |

The automatic checks did not find the sleeve; the author saw it at 100 %. Its depth before and after was not measured. The script prints the residual of the curve on meteor-free pixels (mean and 99th percentile); these values were not recorded.

Settings used:

| Setting | Value | Where set |
|---|---|---|
| Curve resolution | 2048 bins, > 20 pixels per bin | `N`, `ok` |
| Local offset | Gaussian, $$\sigma$$ = 25 px | `GaussianBlur(…, 25)` |
| Meteor zone | layer value > 0.004, dilated 7 × 7 px | `zone` |
| Feather | Gaussian, $$\sigma$$ = 3 px | `t` |
| Zone on the final canvas | > 0.004, dilated 11 × 11 px, $$\sigma$$ = 3 px | `landscape/final_meteor_layers.py`, `m` |

## The brightness curve of the meteors

`landscape/sony_meteor_brightness_variants.py`, `landscape/meteor_tidy.py`, `landscape/nikon_meteors_curve.py`.

The true peak brightness of the 115 meteors spans about 30×. Put through the same stretch as the sky, that shrinks to less than 2×, and the brightest quarter clips to white: every meteor looks the same. Fully linear, most of them are too faint to see. The variants that were built:

| Variant | Mapping of the meteor brightness | Outcome |
|---|---|---|
| Same stretch as the sky | $$\operatorname{asinh}(30 x) / \operatorname{asinh} 30$$ on the pixels | span of the peaks below 2×; brightest quarter clips; all look alike |
| A, linear | pixels scaled so that the meteor at the 90th percentile of peak brightness reaches white | true ratios (about 30×); most meteors too faint to see |
| B | A raised to the power 0.6 | mildly compressed; not chosen |
| C | A raised to the power 0.4 | more compressed; not chosen |
| Designed curve, first version | each meteor scaled as a whole; peak on $$0.30 + 0.95\, t^{0.8}$$; glow from two blur radii | order kept, span about 4×; glow with a bright rim and a plateau; later changed so that the faint meteors are fainter |
| Designed curve, final (used) | peak on $$0.08 + 1.17\, t^{1.5}$$; each trail cleaned; glow from four blur radii | order kept; the faintest stay faint, the brightest clip slightly and look thicker |

The figures 30× and 2× are from the earlier version of this page, 4× from a comment in the script; the span of the final curve was not recorded. The choice between the variants was made by the author by eye.

The final curve works on each meteor's own peak. Let $$p_i$$ be the peak of meteor $$i$$ in linear units (99.9th percentile of its brightness after a Gaussian blur of $$\sigma$$ = 1.5 px), and $$a_5$$, $$a_{97}$$ the 5th and 97th percentile of $$\ln p$$ over all meteors. Then

$$ t_i = \operatorname{clip}\!\left( \frac{\ln p_i - a_5}{a_{97} - a_5},\ 0,\ 1.15 \right), \qquad T_i = T_\mathrm{lo} + (T_\mathrm{hi} - T_\mathrm{lo})\, t_i^{\,q} = 0.08 + 1.17\, t_i^{1.5} , $$

and the meteor layer is the sum of the cleaned meteors, each scaled as a whole so that its peak is $$T_i$$:

$$ M = \sum_i T_i \cdot \operatorname{tidy}\!\left( x_i / p_i \right) . $$

- Each meteor is scaled **as a whole**; its profile along the trail stays as recorded (it tapers naturally). The order of the meteors is kept. The brightest meteors get $$T > 1$$ ($$T = 1.25$$ at the 97th percentile) and clip slightly.
- Each trail is cleaned (`tidy`): only a thin core along its axis is kept (profile $$\exp[-(d / 1.8 \sigma_c)^4]$$ in the distance $$d$$ from the axis, $$\sigma_c$$ between 1.6 and 3.2 px); nothing below 5 % of its peak (smooth step from 5 % to 15 %); the colour is taken from a copy blurred with $$\sigma$$ = 3 px, so there are no pixel-scale colour fringes. A piece is dropped as "not a trail" if it is shorter than 45 px or shorter than 6 times its width.
- The glow is built from $$\Gamma = \sum_i T_i \cdot \operatorname{clip}(M_i, 0, 1)^{2.2}$$ ($$M_i$$ = the scaled meteor $$i$$), so it grows with the brightness, and blurred with four radii with falling weights, so it falls off evenly:

$$ Q = 0.42 \cdot \operatorname{clip}\!\left( 1.6 \sum_{j=1}^{4} w_j\, G_{\sigma_j} * \Gamma,\ 0,\ 1 \right)^{1/1.5}, \qquad (w_j, \sigma_j) = (0.40,\ 2),\ (0.30,\ 5),\ (0.20,\ 12),\ (0.10,\ 28\ \text{px}) , $$

The first version used two radii, $$0.6\, G_3 + 0.4\, G_{10}$$.

Settings used:

| Setting | First version | Final | Where set |
|---|---|---|---|
| $$T_\mathrm{lo}$$ | 0.30 (default) | 0.08 | environment variable `TLO` |
| $$T_\mathrm{hi}$$ | 1.25 | 1.25 | constant `T_HI` |
| Exponent $$q$$ | 0.8 (default) | 1.5 | environment variable `TPOW` |
| Percentiles for $$t$$ | 5th, 97th | 5th, 97th | `a5`, `a97` |
| Cleaning of each trail | off | on | `CLEAN=1` |
| Glow | 2 radii (3, 10 px) | 4 radii (2, 5, 12, 28 px) | `GLOW=even` |
| Meteors | 115 (Sony) | 115 (Sony), 77 (Nikon: 45 + 32) | — |

![left: same stretch as the sky; right: designed curve](images/18_meteor_curve.jpg)

*Left: same stretch as the sky (75 meteors). Right: a first version of the designed curve (115 meteors).*

![linear and two gammas for comparison](images/14_meteor_brightness.jpg)

*For comparison: linear (A) and two gammas (B, C).*

## File formats

Each layer is written as separate TIFFs and all of them as one PSD.

| File | Content | Encoding |
|---|---|---|
| `…_16bit.tif` | one layer; the ground as RGB plus non-premultiplied alpha | $$\operatorname{round}(65535 \cdot \operatorname{clip}(v, 0, 1))$$, zlib |
| `…_32bit.tif` | the same layer in float32 | see below |
| `最终合成_分层.psd` | five layers as in the table at the top, plus the merged picture $$C$$ | 16 bit per channel, RGB, uncompressed, written with `pytoshop` |
| `最终合成.jpg` | the merged picture | 8 bit, JPEG quality 95 |

`landscape/final_meteor_layers.py` writes into a new folder and never into an existing PSD: the author grades inside the delivered PSD, and a re-run must not overwrite that work.

*32-bit float.* Photoshop treats a 32-bit float TIFF as linear light and applies the display encoding itself. A stretched (display-referred) value $$v$$ stored unchanged therefore looks grey. To be shown as intended it has to be stored sRGB-decoded:

$$ v_\mathrm{lin} = \begin{cases} v / 12.92 & v \le 0.04045 \\ \left( (v + 0.055) / 1.055 \right)^{2.4} & v > 0.04045 \end{cases} $$

For an additive layer $$d$$ over a base $$S$$ the decoded layer is $$\max\!\left( \operatorname{dec}(\operatorname{clip}(S + d, 0, 1)) - \operatorname{dec}(S),\ 0 \right)$$, so that base plus layer in linear light gives the same picture. The scripts differ in this:

| Script | 32-bit values written | In Photoshop |
|---|---|---|
| `pipeline/deliver_look.py` (sky deliverables) | sRGB-decoded, values above 1 kept | shown as intended |
| `research/final_layers/layers_out.py`, `layers_by_camera.py` (additive meteor layers) | decoded difference, as above | shown as intended |
| `landscape/final_meteor_layers.py` (the final pictures) | sky and composite sRGB-decoded; meteor body and glow as decoded differences, as above (`landscape/f32tiff.py`) | shown as intended; sky + body + glow added in linear light equals the display-referred sum to 1.8 × 10⁻⁷ (all three finals) |
| `landscape/make_psd.py`, `export_layers.py`, `export_split_layers.py`, `export_split_meteor_glow.py`, `add_meteor_glow.py` (earlier versions) | sRGB-decoded, each layer on its own | each file shown as intended; the layer sum is exact only in the 16-bit files |

Until 11 December 2026 the `landscape/` scripts wrote the display-referred values undecoded, and those 32-bit files looked grey in Photoshop. The finals were rewritten under new names (`…_32bit_修正.tif`); the 16-bit files and the PSD were never affected.

For work in Photoshop the 16-bit files and the PSD of the `landscape/` scripts are the ones to use; their 32-bit files are numerical copies of the layers.

## What this does not solve

- The grading curves are measured from the author's Photoshop result. They reproduce that look and contain no judgement of their own.
- Possible duplicates among the 45 meteors that were already merged into the graded Nikon sky cannot be removed by this procedure (`landscape/README.md`).
- Not measured: the depth of the dark sleeve, the residual of the grading curve, the recombination error after 16-bit quantisation, the difference between $$C_\mathrm{PSD}$$ and $$C$$ at clipped meteors on the mountain edge.
- The meteor brightness curve is a designed look. It keeps the order of the meteors, not their true brightness ratios.

The full commands are in `landscape/README.md` (Chinese). Further scripts: `landscape/export_split_layers.py`, `landscape/export_split_meteor_glow.py`, `landscape/add_meteor_glow.py`.

## Sources

- Porter, T., Duff, T. (1984). Compositing digital images. *Computer Graphics (Proceedings of SIGGRAPH '84)*, 18(3), 253–259.
- Lupton, R., Blanton, M. R., Fekete, G., Hogg, D. W., O'Mullane, W., Szalay, A., Wherry, N. (2004). Preparing red-green-blue images from CCD data. *Publications of the Astronomical Society of the Pacific*, 116, 133–137.
