# Landscape and compositing

[← Home](index.md) · [Sky pipeline](pipeline.md) · [Meteors](meteors.md)

How the mountains are stacked, cut out and joined to the sky, using the Sony picture as the example, and which decisions
about the look were made in code and which were left to Photoshop. Scripts are in `landscape/` and
`pipeline/landscape_stack.py`.

![Sony wide view](images/10_final_sony.jpg)

## 1. Stacking the ground

`pipeline/landscape_stack.py`. The ground does not move on a fixed tripod, so **nothing is registered and nothing is
resampled**:

1. Every RAW frame → Bayer mosaic, float32, black level subtracted.
2. Per-frame normalisation measured on the ground region (offset + scale), because the sky brightness and the moonlight
   change during the series.
3. Per pixel, on the mosaic: winsorized σ-clipping, then a noise-weighted mean in float64 — the same rejection as the sky
   stack. Passing stars, headlamps, cars and aircraft are rejected (about 1.6 % of the samples in the long Sony series).
4. Hot pixels corrected on the stacked mosaic.
5. White balance and demosaicing (Menon 2007) **after** stacking, then camera RGB → linear sRGB.

Stacking before demosaicing keeps the full resolution: every pixel of the result is an average of real measurements of
that colour at that position, not of interpolated values.

**Which frames.** The sky stack of the Sony picture is from 22:51–01:34, but the mountains in it are from an earlier
segment of the same camera (19:02–19:20): at that time the snow was lit more evenly. The σ-clipped stack of that segment (free of star trails) is used for the
mountains, colour-matched to the plain mean of the same frames by a linear fit. Sky and ground of the picture are therefore from **different times
of the same night and the same tripod position**; the mountains are scaled by 1.2 and placed lower on a taller canvas so
that the full sky fits above them.

## 2. Cutting out the mountains

The full method and how an agent was made to do it are on [their own page](matting.md). In short, for the Sony picture:

1. The top rows are sky for certain. From there the sky **grows downward** through pixels that are smooth (low gradient).
2. A smooth brightness model of the sky (2-D cubic) is fitted to what has been found; only pixels that also follow this
   model count as sky. Snow slopes are smooth too, but they do not lie on the sky's surface — this is what keeps them out.
3. Repeat until the sky stops growing; the model follows the sky down into the valleys.
4. Close the last 20–30 px to the rock: any pixel as bright as the sky already found next to it joins the sky.
5. In the composite the mountain mask is pulled in by 4 px and blurred by 1.5 px.

![the cut line](images/16_skyline_overlay.jpg)

The check that matters is numeric: brightness within 5 px inside the edge minus the brighter of "sky outside" and "mountain
further in", every 60 px along the ridge. More than 2–3 levels (of 255) is a visible white rim.

## 3. Joining sky and mountains

Cutting out is half of it. A mountain pasted under a star field looks pasted, because in a real photograph three things
happen near the horizon. `landscape/compose_v3.py` puts them back:

**1. Stars fade toward the horizon (extinction).** A smooth horizon line is derived from the ridge (blurred over 500 px, so
it does not follow every peak). Above it, the star field is blended toward the star-free sky glow, with a strength that
starts slowly high up and reaches its maximum just above the ridge (here: up to 0.6, over a height of 2600 px). The
diffuse sky light is dimmed slightly as well.

**2. Horizon glow.** A faint glow is added above the ridge: light pollution and airglow that the background extraction had
removed from the sky. Its **colour is taken from the ground photo's own sky** just above the ridge, so the mountains and the
air above them belong together. It decays upward as a sum of two exponentials (60 % with scale height 1400 px, 40 % with
three times that), which has a long tail and therefore no visible upper edge.

**3. No dark band.** Going down toward the ridge, the smooth sky light is only allowed to stay equal or get brighter, never
darker (running maximum on a heavily smoothed copy). Without this, a dark strip appears between the bottom of the sky
picture and the ridge.

Two smaller things:

- **Aerial perspective**: the rock and snow directly below the skyline get a little of the sky colour added (decaying over
  300 px), so the farthest ridge is slightly lighter and greyer than the foreground.
- **Edge safety**: in the outermost band of the mountain the result is the darker of "ground" and "new sky", so a trace of
  the photo's own bright sky can never show as a rim.

## 4. Brightness and tone of the mountains

- The ground gets the **same `asinh` stretch as the sky**, and its exposure is set automatically: the ground photo's own sky
  just above the ridge must come out as bright as the new sky's glow at the same place. The mountain thereby keeps the
  brightness ratio to the sky right above it that it had in the photograph.
- A tone curve on the mountain only (power curve on luminance): mid-tones to 0.085, brightest snow to 0.42, with a soft
  shoulder above 0.8. The snow stays clearly below white, which leaves room for the meteors and stars to be the brightest
  things in the picture.
- Warm patches where floodlights hit the cliffs are pulled back to the brightness and colour of the rock around them.
- The mountain layer of the modified Nikon is neutralised on the bright snow (the raw colour is purple).

## 5. What was decided in Photoshop

The colour grading of the sky was done **by hand in Photoshop**: curves and brightness/contrast layers on top of the sky,
the meteor layer in Screen, the glow in Linear Dodge. `landscape/ps_adjust_fit.py` measures the net effect of that layer
stack from the delivered layers and the saved result — a per-channel curve on meteor-free pixels, plus the top adjustment
fitted on the meteor pixels — and `py_sky.py` reproduces it. A re-run therefore needs no Photoshop, but the look itself
was chosen by eye.

The final colour balance between sky and ground is deliberately **not** automated. The scripts deliver neutral, matched
layers; how warm the snow or how blue the sky should be is a matter of taste and is set in Photoshop on the layered file.
Trying to guess it in code produced several rounds of variants and no decision.

## 6. Output

One layered PSD: ground (cut out), ground (complete, hidden), meteor glow, meteors, sky without meteors — see
[the layered output](layers.md). A 10-bit HDR HEIC (BT.2100 PQ) can be written from the finished picture with
`landscape/export_hdr_heic.py`: the picture is unchanged up to 60 % of white, and the highlights above — meteor cores,
bright stars — are expanded smoothly up to 4× SDR white. This is an expansion of the graded picture, not recovered sensor
data.

## 7. Limits

- Sky and mountains of the Sony picture are from different hours of the same night. In the Nikon picture two mountain
  stacks facing different directions are joined; it is not a real panorama, and about 500 px of sky in the valley is filled
  with star texture borrowed from higher up.
- The cut-out relies on a smooth sky; clouds or branches against the sky break it.
- The mask is computed at quarter resolution; the edge is accurate to about 4 px.
