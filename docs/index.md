---
title: Geminids 2025 — sky, meteors and mountains
---

<div class="hero">
<div class="eyebrow">Geminid meteor shower · 13/14 December 2025</div>
<h1>Seventy-seven meteors, one night, no tracking mount</h1>
<p class="intro">Two cameras on fixed tripods under the Jungfrau. Sky, meteors and mountains processed separately in Python, from RAW frames to a layered Photoshop file.</p>
<p class="meta">Nikon D600 (astro-modified) + 35 mm f/1.8 · Sony A7C II + 16 mm f/2.8 · code written with an AI coding agent</p>
<div class="hero-stats">
<div class="hero-stat"><b>4713</b><span>frames from two cameras</span></div>
<div class="hero-stat"><b>14 <small>h</small> 07 <small>min</small></b><span>shutter open in total</span></div>
<div class="hero-stat"><b>77</b><span>meteors in the picture</span></div>
<div class="hero-stat"><b>451</b><span>sky frames stacked, 1 h</span></div>
<div class="hero-stat"><b>0.16 <small>px</small></b><span>star alignment error (median)</span></div>
<div class="hero-stat"><b>0</b><span>dark frames, flat frames or targets</span></div>
</div>
</div>

On the night of 13/14 December 2025 two cameras on fixed tripods, without a tracking mount, recorded 4713 frames
(14 h 07 min of exposure) of the Geminid meteor shower. This site documents the complete processing chain that turns those
frames into one picture with the sky, the meteors, the meteor glow and the landscape on separate layers. No dark frames,
flat frames or calibration targets were used: defective pixels, vignetting and lens distortion are all estimated from the
light frames. Frames are registered by one 3-D rotation each, through a radial-distortion camera model calibrated on the
stars and verified against the sidereal rate (15.05 °/h measured, 15.041 °/h expected). The sky is a σ-clipped weighted
mean of 451 frames; meteors are detected by frame differencing, filtered by radiant geometry and a k-nearest-neighbour
classifier, confirmed by a person, and extracted as frame minus the median of its registered neighbours. All data stay in
32-bit linear float until a single stretch at export. The colour grading of the final picture was done by the author in
Photoshop and is not part of the pipeline.

![Nikon view, 77 meteors](images/11_final_nikon.jpg)

*Nikon view: 77 meteors over mountains taken by the Nikon itself. Sky, meteors and landscape were processed
separately and composited.*

<div class="toc" markdown="1">
Contents of this page: [1. Cameras and frames](#1-cameras-and-frames) · [2. Exposure in numbers](#2-exposure-in-numbers) · [3. The pipeline at a glance](#3-the-pipeline-at-a-glance) ·
[4. Parameters](#4-parameters) · [5. How each claim was checked](#5-how-each-claim-was-checked) · [6. What kind of picture this is](#6-what-kind-of-picture-this-is) ·
[7. Detailed pages and code](#7-detailed-pages-and-code)
</div>

## 1. Cameras and frames

| | Camera 1 | Camera 2 |
|---|---|---|
| Body | **Nikon D600**, astro-modified | **Sony A7C II** |
| Lens | 35 mm at f/1.8 | 16 mm at f/2.8 |
| ISO | 1600 | 3200 |
| Exposure per frame | 8 s | 15 s |
| Mount | fixed tripod | fixed tripod |
| Night frames | 2013 | 2700 |
| First – last frame (local time) | 21:18 – 04:46 | 17:14 – 06:24 |
| Shutter open in total | 4 h 27 min | 9 h 40 min |
| Role | the picture above | wider field; 22 of its meteors are projected into the picture above |

Both cameras together: **4713 frames, 14 h 07 min**. All figures are read from the EXIF data of the frames and from the
stack logs. The two camera clocks differ by 3508 s; the offset was determined from meteors recorded by both cameras.

## 2. Exposure in numbers

What went into the picture above:

| Layer | Frames | Time of night | Integration |
|---|---|---|---|
| Sky | 451 × 8 s | 02:42 – 04:04 | **1 h 00 min** |
| Mountains, left | 113 × 8 s | 04:28 – 04:44 | 15 min |
| Mountains, right | 632 × 8 s | 21:18 – 22:52 | 1 h 24 min |
| **Stacked in total** | **1196** | | **2 h 39 min** |
| Meteors | 77 single frames | whole night | 8 s or 15 s each |

- Canvas: 6750 × 4956 px. On this widened canvas each sky pixel is covered by a median of 251 frames (about 33 min).
- Meteors: 77, of which 55 were recorded by the Nikon and 22 by the Sony. Peak brightness spans a factor of about 50.

## 3. The pipeline at a glance

Each step is described in detail, with its settings and checks, on the page linked in the last column.

| # | Step | Method | Check | Detail |
|---|---|---|---|---|
| 1 | RAW development | black level, hot-pixel repair and flat on the Bayer mosaic; Malvar–He–Cutler demosaic; camera matrix; float32, no gamma, no clipping | — | [pipeline §2](pipeline.md#2-developing-a-raw-frame) |
| 2 | Hot pixels | pixel is an outlier in ≥ 90 % of 60 frames at different pointings | count plausible | [§3](pipeline.md#3-hot-pixels) |
| 3 | Vignetting | median of 60 normalised sky frames, radial model fitted per Bayer channel | corner 30–31 % of centre | [§4](pipeline.md#4-vignetting-a-flat-from-the-night-sky-itself) |
| 4 | Camera model | pinhole with radial distortion, pixel ↔ unit vector | — | [§5](pipeline.md#5-geometry-the-camera-model) |
| 5 | Lens calibration | shared (f, k1, k2) and one rotation per frame pair, fitted to star positions | sidereal rate 15.05 °/h; 0.16 px median | [§6](pipeline.md#6-lens-calibration-from-the-stars) |
| 6 | Alignment | star triangles in angular coordinates, Kabsch rotation, keyframe chain; one Lanczos-4 resampling | stars at centre and corners | [§7](pipeline.md#7-alignment-one-rotation-per-frame) |
| 7 | Residual registration (16 mm) | phase correlation in 384 px tiles, degree-5 shift field composed into the mapping | 0.5–0.8 px median residual | [§8](pipeline.md#8-residual-registration-for-the-16-mm-lens) |
| 8 | Sky masks | median of a segment, horizon by dynamic programming | overlay images | [§9](pipeline.md#9-sky-masks) |
| 9 | Stack | per-frame degree-2 background; winsorized σ-clipping (k = 3); inverse-variance weighted mean | frame-count map | [§10](pipeline.md#10-per-frame-background-then-the-stack) |
| 10 | Star colour | per-channel gains that make the median field star white | median star B/G, R/G = 1.00 | [§11](pipeline.md#11-star-colour-calibration) |
| 11 | Background extraction | polynomial surface on a grid of box medians, bright boxes rejected | model free of Milky Way | [§12](pipeline.md#12-background-extraction) |
| 12 | Chromatic PSF equalisation | Richardson–Lucy re-focus of R and B to the PSF of G, 10 iterations | blue fraction in star ring 41 % → 13 % | [§13](pipeline.md#13-blue-rings-around-stars-richardsonlucy) |
| 13 | Star reduction | erosion of the star component only | 100 % crops | [§14](pipeline.md#14-star-reduction-and-the-second-background-pass) |
| 14 | Meteor detection | frame difference, line search (thresholded components; Hough on previews), radiant gate, same-track test, kNN on 12 features | precision 0.92, recall 0.99 against the reviewed list (not an independent test) | [meteors §1](meteors.md#1-detection) |
| 15 | Meteor selection | review page: frame and difference side by side, confirmed by a person | 77 of 88 confirmed | [meteors §1](meteors.md#how-the-meteors-were-selected) |
| 16 | Meteor extraction | frame minus median of registered neighbours | 200 % crops | [meteors §2](meteors.md#2-cutting-a-meteor-out-of-its-frame) |
| 17 | Meteor brightness, cleaning, glow | per-meteor scaling on a designed curve; profile along the fitted axis; glow as a separate layer | no dark sleeve, no star residue | [meteors §4–6](meteors.md#4-brightness-why-the-first-version-looked-flat) |
| 18 | Ground stack | mean on the Bayer mosaic, no registration | — | [landscape](landscape.md) |
| 19 | Ground cut-out | smooth-sky model, region growing, mask pulled in and feathered | rim excess < 2 levels of 255 | [matting](matting.md) |
| 20 | Compositing | ground over sky; stars fade toward the horizon; horizon glow | no dark band | [landscape](landscape.md) |
| 21 | Stretch and export | one asinh stretch for all layers; 16-bit and 32-bit TIFF, layered PSD | layers recombine to the final picture | [§15](pipeline.md#15-stretch-and-export), [layers](layers.md) |
| 22 | Colour grading | by the author in Photoshop | — | not part of the pipeline |

## 4. Parameters

### 4.1 Calibration, measured from the light frames

| Quantity | Nikon D600 + 35 mm | Sony A7C II + 16 mm |
|---|---|---|
| Focal length f (px, half-size image) | 2963.5 | 1613.0 |
| Radial distortion k1 / k2 | −0.0442 / +0.0052 | −0.0951 / +0.0302 |
| Star position error (median) | 0.16 px | 1.17 px before, 0.5–0.8 px after residual registration |
| Sidereal-rate check (expected 15.041 °/h) | 15.05 °/h | self-calibration failed (24.0 °/h); refined against the Nikon |
| Vignetting, corner / centre (R, G, B) | 30 %, 31 %, 31 % | 30 %, 30 %, 31 % |
| Star PSF σ (R, G, B) | 1.12, 0.97, 1.56 px | not measured |
| Star-colour gains (R, G, B) | not listed here | 1.458, 1, 0.821 (7919 stars) |

### 4.2 Processing parameters

| Step | Parameter | Value |
|---|---|---|
| Hot pixels | frames / required outlier fraction | 60 / 90 % |
| Flat | frames; model | 60; log V = a·r² + b·r⁴ + c·r⁶ |
| Star finding | threshold; stars kept | 6 σ; 500 |
| Matching | stars used; triangle tolerance; inlier radius; minimum inliers | 160; 1.5 px; 2.5 px; 8 |
| Keyframes | maximum spacing | 25 frames |
| Resampling | kernel; mapping grid | Lanczos-4; 16 px |
| Residual registration | tile; shift-field degree; iterations | 384 px; 5; 3 |
| Per-frame background | binning; polynomial degree; rejection | 16×; 2; +2 σ / −4 σ |
| Stack | winsorizing; rejection | 3 rounds at ±1.5 σ; k = 3 σ |
| Background extraction | degree used (degrees run) | 4 (2, 3, 4) |
| Richardson–Lucy | iterations; photometry aperture after | 10; r < 7 px |
| Star reduction (v1.2) | radius; brightness; threshold | −2 px; ×0.6; 5 σ |
| Stretch | black point; span; curve | 5th percentile per channel; common 99.8th percentile; asinh(30x)/asinh(30) |
| kNN classifier | k; features; weights; training set | 5; 12; ×3 radiant miss, ×2 same track, ×2 second camera; 63 meteors + 50 non-meteors |
| Radiant gate | maximum miss | 2.5° |
| De-duplication | direction; across-track distance; overlap | 4°; 70 px; 30 % |
| Meteor brightness curve | T = 0.08 + 1.17·t^1.5 | t = position of log peak between its 5th and 97th percentile |
| Meteor glow | Gaussian σ (weights) | 2, 5, 12, 28 px (0.40, 0.30, 0.20, 0.10) |
| Ground cut-out | acceptance | rim excess below about 2 levels of 255 |

## 5. How each claim was checked

| What is claimed | How it was checked |
|---|---|
| The lens model is physically right | the fitted sky rotation rate is 15.05 °/h (Nikon). For the Sony 16 mm the same test **failed** (24.0 °/h); the model was refined against the Nikon and the remainder removed by residual registration |
| Frames are registered | median star position error 0.16 px (Nikon); 0.5–0.8 px, 90th percentile 1.6–1.8 px (Sony, 70 min from the reference) |
| Channels are equally sharp after step 12 | blue fraction in the star ring 41 % → 13 %; median star B/G = R/G = 1.00 with a large aperture |
| The classifier is not trusted alone | leave-one-out: kNN precision 0.84, recall 0.90; radiant rule precision 0.95, recall 0.89; both required, then a person confirms |
| The cut-out has no white rim | rim excess along the whole ridge below about 2 levels of 255, plus 100 % tiles of the worst places |
| The layers are consistent | sky + meteors + glow + ground recombine to the final picture at float precision |

## 6. What kind of picture this is

- It is a composite. The sky, the mountains and the meteors were recorded at different times of the same night from the
  same tripod position. The meteors are a whole night's worth, each placed where it was relative to the stars.
- The landscape is processed (stacked, cut out, joined); about 500 px of sky inside the valley is filled with star texture
  borrowed from higher up.
- 22 of the 77 meteors were recorded by the Sony and projected into the Nikon view by star alignment.
- The colour grading of the sky was first made by hand in Photoshop; Python measures those curves and applies them. A re-run
  needs no Photoshop, but the look was a person's decision.
- Not verified: the appearance of the HDR export on an HDR display; the exact meteor count was not re-checked piece by piece.
- The processing code was written with an AI coding agent and checked on 100 % crops; the photographs, the choice of what
  to show and the final colour grading are the author's.

## 7. Detailed pages and code

| Page | What it covers |
|---|---|
| **[The sky pipeline, step by step](pipeline.md)** | RAW development, hot pixels, vignetting, camera model, lens calibration, alignment, stacking, colour, background, Richardson–Lucy, star reduction, stretch |
| **[Meteors](meteors.md)** | detection, the kNN classifier, the review page, extraction, brightness curve, cleaning, glow |
| **[Landscape and compositing](landscape.md)** | ground stack, joining to the sky, horizon glow, tone |
| **[Cutting out the mountains, and how to let an agent do it](matting.md)** | segmentation in detail, where white edges come from, how an AI agent can find and fix them |
| **[Layered output](layers.md)** | what the delivered PSD contains |
| **[A comet on a tracking mount](comet.md)** | a second project, comet C/2023 A3 (Turkey, 2024), sharing the RAW development and the layer conventions; mostly new code: three alignments of one set of frames, comet layers, cleaning the star layer, driving Photoshop from the agent |
| [Summary in numbers](summary.md) | the tables of sections 1–2 on one page |

Code: [github.com/Wang-Zhiping/geminids-2025-processing](https://github.com/Wang-Zhiping/geminids-2025-processing).
The repository holds code and small illustrations only, no raw data.

For AI agents: [AGENTS.md](https://github.com/Wang-Zhiping/geminids-2025-processing/blob/main/AGENTS.md) — how to apply this pipeline to another shoot.
