# Meteors: finding them, cutting them out, making them look right

[← Home](index.md) · [Sky pipeline](pipeline.md) · [Landscape and compositing](landscape.md)

The sky stack rejects meteors on purpose. They come back as a separate layer on black, added on top of the sky
(Linear Dodge). This page follows a meteor from detection to the final layer, including what did **not** work.

## 1. Detection

`pipeline/detect_meteors.py`, `research/meteor_review/`.

1. **Candidates**: each frame minus the (dilated) maximum of its neighbours, shifted onto it. Only *new* light remains.
   Threshold, Hough lines → long thin streaks.
2. **Radiant test**: a meteor of the shower lies on a great circle through the Geminid radiant (RA 112.3°, Dec +32.5°).
   The circle must pass within 3° of it, and the radiant must not lie between the two ends of the streak.
3. **Same-track test**: if the frames ±1, ±2 show a bright line on the same great circle (normals within 1°), it is a
   satellite or an aircraft — those continue from frame to frame; a meteor does not.
4. **kNN classifier** on 12 features (radiant offset, length, signal-to-noise, brightness variation along the streak,
   width, how concentrated it is, breaks, shape of the ends, …).
5. **Manual review** on a tick-box page showing frame and difference side by side: 77 of 88 new candidates confirmed.

Cross-check with MetDetPy (open-source YOLOv5 detector, called but not included):

| | precision | recall |
|---|---|---|
| this method (Geminids) | 0.92 | 0.99 |
| MetDetPy | 0.68 | 0.90 |
| found by both | 120 of 120 correct | — |

MetDetPy found 3 thin meteors that were missed here (1 px wide lines removed by a morphological opening).

![meteors found only by MetDetPy](images/06_metdetpy_extra.jpg)

## 2. Cutting a meteor out of its frame

`pipeline/meteor_layer.py extract`. This is the step that decides how clean the layer can ever be.

**What works best: subtract the neighbours, not a blurred copy of the frame itself.**

1. Develop the meteor frame with the same float pipeline as the sky (hot pixels, flat, demosaic, colour matrix).
2. Take its neighbours (±1, ±2 frames, same exposure, no meteor in them) and **register them onto the meteor frame** by
   the star rotation of the [alignment step](pipeline.md#7-alignment-one-rotation-per-frame).
3. `meteor = frame − median(neighbours)`. Stars, sky glow, vignetting and the ground cancel, because they are the same in
   the neighbours. What stays is the meteor plus the noise of one frame.
4. Keep only a feathered band around the detected streak.
5. Resample onto the canvas of the sky stack with Lanczos-4, using each frame's own rotation: the meteor lands where it was
   **relative to the stars**.

Why not a high-pass or a mask on the frame itself: a star lying on the trail, or the Milky Way behind it, stays in the
meteor layer and is then added to the sky a second time.

Each meteor is saved as a small piece with its bounding box, so meteors can be dropped or re-weighted later without
recomputing anything.

**First cleaning** (`clean_piece`): the streak is a straight line, so the piece is rotated to make it horizontal, smoothed
**only along the streak** (averages the single-frame noise, keeps the cross-section sharp), cut to a band of 2.5× the
measured cross-section width, and its ends are cut where the signal drops into the noise.

## 3. Two cameras, one picture

- The two camera clocks differ by 3508 s; found by matching meteors seen by both.
- A meteor recorded by both cameras is kept once (matched by time < 40 s and direction < 3°).
- Sony frames are scaled to the Nikon by the flux of the same stars, per ISO/exposure setting, and corrected for the Sony's
  vignetting. Pairs of meteors seen by both cameras give the final colour correction: meteor light is line emission, not
  starlight, and needs different factors (G ×1.94, R ×1.42, B ×0.96).
- **True position**: only meteors that were inside the frame. A second version rotates meteors from outside the frame about
  the radiant axis into the picture; the final pictures use true positions.

## 4. Brightness: why the first version looked flat

Measured on the 115 meteors of the Sony picture: their true peak brightness spans about **30×**. Put through the same
`asinh` stretch as the sky, that shrinks to less than **2×** (0.56–1.39 of white), and the brightest quarter clips. Every
meteor looks equally bright — which is what the first version looked like.

Tried:

| Version | What it does | Verdict |
|---|---|---|
| same stretch as the sky | `asinh` on the layer | flat, all meteors alike |
| A, linear | true ratios, 90th percentile = white | honest, but most meteors are invisible |
| B, C | gamma 0.6 / 0.4 on the layer | better, but the gamma also lifts the noise and fringe around each trail |
| D | **per-meteor** scaling, curve on the peak | faint ones still too bright |
| **E3 (final)** | same, steeper curve, cleaned trails | chosen |

The decisive change is to stop applying a curve to **pixels** and apply it to **meteors**:

- each meteor is scaled as a whole, so its own profile along the trail — bright in the middle, tapering at both ends —
  stays exactly as recorded;
- its peak is placed at `T = 0.08 + 1.17 · t^1.5`, where `t` is the position of its log peak brightness between the 5th and
  97th percentile of all meteors.

So the order is kept, the faintest meteors sit at 8 % of white, a typical one well below half, and the few brightest clip
slightly, which makes them look thicker — as bright meteors do.

![left: same stretch as the sky; right: designed curve](images/18_meteor_curve.jpg)

## 5. Making each trail clean

With the faint meteors pushed down, what remained ugly was the trails themselves: fat, fuzzy, with coloured fringes.
`landscape/meteor_tidy.py`, per meteor:

1. Find the trail axis by a brightness-weighted principal-axis fit.
2. Reject pieces that are not trails: shorter than 45 px or less than 6× as long as wide (fragments, residue of a star).
3. Keep only a **thin core** along the axis: a flat-topped profile `exp(−(d / 1.8σ)⁴)`, with σ from the measured width but
   clipped to 1.6–3.2 px — meteors projected from the other camera are blurred by resampling and would otherwise be fat.
4. Nothing below 5 % of the meteor's own peak (soft threshold up to 15 %): removes the fuzz at the ends.
5. Colour taken from a 3 px blur along the trail, at 80 % saturation: no pixel-scale colour fringes.

**The thing that looked like bad cut-outs but was not.** After all this the meteors still looked coarse in the composite.
The cause was not in the meteor layer at all: the **sky** underneath had a slightly darker band beside each trail. The sky
without meteors had been built as the darker of "graded picture" and "plain sky through the same curve" inside the meteor
zone, and the graded picture carries a darker fringe next to bright trails. The minimum kept it — a dark sleeve around every
meteor, which reads as a thick, dirty outline. Using the plain sky layer directly, with a feathered edge, removed it.

## 6. Glow

A meteor without glow looks like a scratch; with a wrong glow it looks like a tube.

- First recipe: blur of the layer at two radii (3 and 9–10 px), with a gamma. It gave a bright rim and then a plateau — a
  visible edge to the halo.
- Final recipe (`glow_even`): the source is the cleaned trail raised to the power 2.2 and weighted by the meteor's
  brightness (so only bright meteors glow noticeably); it is blurred at **four radii with falling weights**
  (σ 2, 5, 12, 28 px; weights 0.40, 0.30, 0.20, 0.10) and summed. The sum of several Gaussians falls off continuously,
  without a rim.
- The glow is its own layer (Linear Dodge), so its strength can be changed in Photoshop with the opacity slider.

## 7. The Nikon picture

Same curve, same cleaning, same glow (`landscape/nikon_meteors_curve.py`), with one difference in how the meteors are
separated: 45 of the 77 exist only as a finished layer, not as single pieces. They are separated by their recorded trail
lines (a band around each line); the 32 added later come from their raw pieces. One meteor too short for the axis fit is
kept with the threshold only.

Next: [Landscape and compositing](landscape.md) · [The layered output](layers.md)
