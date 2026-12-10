**English** · [中文](zh/layers.md)

# Layered output: Photoshop only at the end

[← Home](index.md)

All earlier steps — stacking, cutting out the mountains, joining, applying the grading curves, compositing, splitting into
layers, writing the PSD — are done by Python. The result is one layered PSD that opens like this; masks, curves or meteor
strength can then be fine-tuned in Photoshop.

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

## How sky and meteors are kept apart

The sky under the meteors is not inpainted. Sky and meteors are separate stacks in the raw data: outside the meteors the
graded sky is used as it is; where the meteors were, the plain meteor-free sky layer is pushed through the same grading curve,
with a feathered edge.

One trap worth recording: at first the meteor zone took the *darker* of "graded picture" and "plain sky through the curve".
The graded picture has a slightly darker band beside many trails, so the minimum kept that band — a dark sleeve around every
meteor. Using the plain sky layer directly inside the zone removed it.

## The brightness curve of the meteors

The true peak brightness of the 115 meteors spans about 30×. Put through the same stretch as the sky, that shrinks to less
than 2×, and the brightest quarter clips to white: every meteor looks the same. Fully linear, most of them are too faint to see.

The final curve works on each meteor's own peak:

- Each meteor is scaled **as a whole**; its profile along the trail stays as recorded (it tapers naturally).
- Its peak lands on `T = 0.08 + 1.17 · t^1.5`, where `t` is the position of the meteor's log brightness between the 5th and
  97th percentile of all meteors. The order is kept; the faintest stay faint, the brightest clip slightly and look thicker.
- Each trail is cleaned: only the thin core along its axis, nothing below 5 % of its peak, no pixel-scale colour fringes;
  fragments that are not trails are dropped.
- The glow is a sum of four blur radii with falling weights, so it falls off evenly, and it grows with the brightness.

![left: same stretch as the sky; right: designed curve](images/18_meteor_curve.jpg)

*Left: same stretch as the sky (75 meteors). Right: a first version of the designed curve (115 meteors).*

![linear and two gammas for comparison](images/14_meteor_brightness.jpg)

*For comparison: linear (A) and two gammas (B, C).*

Scripts: `landscape/sony_meteor_brightness_variants.py`, `landscape/split_sky_meteors.py`, `landscape/final_meteor_layers.py`, `landscape/nikon_meteors_curve.py`,
`landscape/export_split_layers.py`. The full commands are in `landscape/README.md` (Chinese).
