# Cutting out the mountains, and how to let an agent do it

[← Home](index.md)

Two things: how the mountains are separated from the sky of the landscape photo, and how to hand that job to an AI agent
(Claude Code here) instead of tracing the ridge by hand in Photoshop. Scripts are in `landscape/`.

## 1. The problem

The landscape is a stack of long exposures of snow mountains; the sky comes from another picture. Three difficulties:

1. **Snow is as bright as the sky.** Under moonlight a snow slope and the sky have about the same brightness; a threshold
   cannot separate them.
2. **The edge has almost no tolerance.** Cut too shallow and the mountain carries a rim of the photo's own bright sky — a
   white edge against the dark star field. Cut too deep and the ridge loses a strip.
3. **Vignetting and gradients.** The sky changes from top to bottom and from centre to corner; there is no single
   "sky brightness".

## 2. The method

`landscape/sky_segment_clean.py`, on the log brightness at quarter resolution, in five steps.

**1. Flood from the top.** The top rows are certainly sky and serve as the seed. What marks the sky is not that it is bright
but that it is *flat*: low gradient. The flood only passes through low-gradient pixels and stops at rock texture.

**2. A smooth brightness model of the sky.** A 2-D cubic polynomial is fitted to the sky found so far. A pixel counts as sky
only if its brightness also follows this model. This is what keeps the snow slopes out: they are flat too, but they do not
lie on the sky's smooth surface.

**3. Iterate until it stops growing.** Each round refits the model on the larger sky, so the model follows the sky down into
the valleys; stop below 0.3 % growth. Dark corners get one extra pass with a wider tolerance, the outermost columns use the
gradient alone.

**4. Carry the line up to the rock (the step that is easy to miss).** The sky found so far stops 20–30 px short of the rock:
the gradient is high at the edge, and the morphological opening eats a strip. That strip, left in the ground layer, is the
white edge. So the sky grows once more: any pixel as bright as the **sky already found nearby** joins it (no gradient test,
no global model), a dozen pixels at most, until it reaches the rock.

**5. Clean up.** Fill small holes in the sky (stars), drop small specks, keep the large mountain only. Output: a mask and a
smooth skyline.

Compositing (`landscape/compose_v3.py`) adds two safety nets: the mountain mask is pulled in by a few pixels, and the colour
of the outermost band is the darker of "ground" and "new sky", so a trace of the old sky can never be brighter than the new one.

![the cut line on the landscape](images/16_skyline_overlay.jpg)

*The green line should run along the rock, with no bright gap in between.*

## 3. Joining two mountain stacks

One composite joins two stacks that face different directions (`landscape/nikon_two_ground_merge.py`): the front one covers
the back one. Here the white edge has another origin: the front mountain carries the sky of **its own photo**, which shows as a
bright band on the snow behind it. The front mask is therefore pulled in further where it covers the back mountain (17 px)
than where it meets the sky (3 px).

## 4. How to let an agent do it

The agent does not get the cut-out right in one go. What matters is that it can **see for itself what is wrong**.

**1. Do not let it judge from the whole picture.** A white edge is invisible on a picture scaled to one screen. Make it tile
100 % crops along the whole ridge (`landscape/check_ridge_tiles.py`), then enlarge suspicious places 4× next to the original
ground photo and the cut line.

**2. Give it a number.** "Is there still a white edge?" answered by eye invites wishful thinking.
`landscape/check_rim_brightness.py` measures every 60 px along the ridge: brightness within 5 px inside the edge, minus the
brighter of the sky outside and the mountain further in. More than 2–3 levels (of 255) is a visible rim; it also writes crops
of the six worst places.

![the worst rims, found automatically](images/17_rim_check_tiles.jpg)

**3. Measure again after every change; do not accept "should be fine now".** Ask for the number before and after. Here: 3–6
levels on the single-stack version, at most 1 after the fix.

**4. Make it draw its intermediate results.** Masks, cut lines, model residuals, overlaid on the picture. Several problems
only showed up this way:
- the cut line stopping 20–30 px short of the rock (the origin of step 4 above);
- a single-precision polynomial fit that became unstable and left a rectangular hole in the mask;
- two intermediate files whose names differed only in case (`nkCa` / `nkCA`) overwriting each other on a case-insensitive disk.

**5. Describe the symptom, not the method.** The instructions actually given were of the kind "make the transition more
natural", "there are still some white edges", "isn't there a white edge at the seam too?". Saying **where** it looks wrong
helps far more than saying how to fix it; let the agent find the cause in the enlarged crops.

**6. Look at the result yourself, at 100 %.** The agent's own check found no rim on the meteor layers; the remaining problem
— a dark sleeve around each meteor in the *sky* layer — was only found after the author said the meteors still looked unclean.

**7. Make it state what it did not achieve.** For example: the joined mountains are not a real panorama; about 500 px of sky
in the valley is synthetic; the mountain names depend on an assumed location and were not verified.

## 5. Limits

- The method relies on a smooth sky. Clouds, branches reaching into the sky or strong light-pollution streaks break steps 1–2;
  then another method or a hand-drawn rough skyline is needed (`landscape/sky_segment.py`).
- The mask is computed at quarter resolution, so the edge is accurate to about 4 px; the pull-in and the darker-of-two rule
  cover the rest.
- Where the ridge itself is snow facing away from the moon, snow and sky hardly differ, and the line may bite slightly into
  the snow.
