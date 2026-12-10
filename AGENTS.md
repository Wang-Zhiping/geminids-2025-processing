# Guide for AI agents: processing another night with this repository

Read this first if you are an AI coding agent asked to process a new set of night-sky frames (fixed tripod, with or
without meteors, with or without a landscape) using this repository. It tells you what is reusable as it is, what must be
adapted, in which order to work, what to measure after every step, and when to stop and ask the person.

Background reading, in this order: `docs/pipeline.md` (sky), `docs/meteors.md`, `docs/landscape.md`, `docs/matting.md`,
`docs/layers.md`, `docs/BASELINE_en.md` (exact commands of the baseline run).

## 0. What kind of code is where

| Folder | Reusable? | Notes |
|---|---|---|
| `pipeline/` | **Yes, command-line tools.** | Paths and frame ranges are arguments. Start here. |
| `research/meteor_review/` | Mostly. | Detection refinements, the review page (`sheet.py`), comparison with another detector. Some paths are hard-coded. |
| `research/final_layers/` | As a pattern. | Export of final layers; file names of this project. |
| `landscape/` | **As a pattern, not as a tool.** | Written for two specific pictures: hard-coded paths (`M = ...` at the top), canvas sizes, crop columns, tone values. Copy the script you need, change the constants, keep the method. |

Do not assume a script in `landscape/` will run on new data unchanged. Read it, state which constants are specific to the
old picture, and change them.

## 1. Before you start: ask the person

Ask once, then proceed:

1. Where are the RAW frames, and where may working data go (it needs tens to hundreds of GB)?
2. Camera(s), lens, whether the tripod was moved or re-pointed during the night.
3. What is wanted: sky only, sky + meteors, with a landscape? One picture or several versions?
4. Which meteor shower (radiant RA/Dec), if any.
5. May long jobs run now? (A full stack takes hours and uses all cores.)

Never guess 2 and 4; read EXIF for exposure, ISO, focal length and time.

## 2. Working rules

- **Linear float until the end.** No gamma, no clipping, no 8-bit intermediate. One stretch at export.
- **Never overwrite** a delivered file or a PSD the person may have edited. New version = new file name.
- **Variants instead of decisions of taste.** If a choice is about look (stretch strength, star reduction, colour), produce
  two or three versions and let the person choose. Do not iterate on taste alone.
- **Check on 100 % crops and with numbers**, never on a picture scaled to fit the screen. Every step below names its check.
- **Say what was not achieved or not verified.** A result that is "probably fine" is reported as not verified.
- Long jobs run in the background; do not kill a running job to try another idea — start a variant.
- File names of intermediate products must differ by more than letter case (some disks are case-insensitive).

## 3. Order of work and what to check

Each line: tool → what to verify before going on.

**Survey**
1. EXIF table of all frames (time, exposure, ISO, focal length). Split the night into **segments**: a segment ends where
   the time gap is large or the pointing changes. `pipeline/segment_survey.py`.
   *Check:* list the segments with times and frame counts and show it to the person.

**Calibration from the light frames** (no darks or flats needed)
2. Sky/ground mask per segment: `pipeline/sky_masks.py`. *Check:* the overlay images; the mask must not include any ground.
3. Hot pixels: `pipeline/sky_stack.py hotmap` (frames from several pointings). *Check:* count is plausible (tens to a few hundred ppm).
4. Vignetting: `pipeline/flat_model.py`. *Check:* printed corner brightness (20–60 % is normal for a fast wide lens);
   the preview is smooth and centred.

**Geometry**
5. Star lists and keyframe rotations: `pipeline/meteor_composite.py` (alignment part).
6. Lens: `pipeline/calibrate_lens.py`. ***Check, mandatory:* the printed sky rotation rate must be 15.04 °/h.** If it is
   not (it failed for a 16 mm lens here), the lens model is wrong: do not trust it, use it only as a starting point and
   plan for residual registration (step 8).

**Stack**
7. `pipeline/sky_stack.py warp` → `bgfit --deg 2` → `stack --frame-bg`.
8. *Check:* stars at the centre **and in all four corners** of the stack at 100 %. Elongated or doubled stars in the
   corners = registration error → `sky_stack.py refimage`, then `warp --refine`. Compare star width before and after.
9. *Check:* the frame-count map; pixels covered by few frames are noisy and should be cropped or flagged.

**Colour and background**
10. `pipeline/star_color.py` (median star white), `pipeline/bg_extract.py --degree 2 3 4`.
    *Check:* the background-model image must not contain the Milky Way or nebulae (then the degree is too high).
    Deliver the degrees as variants if unsure.
11. If stars have coloured rings: measure the PSF width per channel first. Only if they differ: `pipeline/star_ca_fix.py`.
    *Check:* median star colour with a large aperture ≈ 1.00; no rings around saturated stars.

**Meteors** (if wanted)
12. Detect: `pipeline/detect_meteors.py`; refine with the radiant and same-track tests in `research/meteor_review/`.
13. **A person confirms.** Build the review page (`research/meteor_review/sheet.py`), ask the person to tick, read the
    result back. Do not put unreviewed candidates into a picture.
14. Extract: `pipeline/meteor_layer.py extract` (frame minus median of registered neighbours), then `compose`.
    *Check:* each meteor on a 200 % crop over the sky — no star residue on the trail, no dark or bright band beside it.
15. Brightness and cleaning per meteor, glow as a separate layer: pattern in `landscape/sony_meteor_brightness_variants.py`,
    `landscape/meteor_tidy.py`. Deliver at least two strengths.

**Landscape** (if wanted)
16. Ground stack without registration: `pipeline/landscape_stack.py`.
17. Cut out the ground: `landscape/sky_segment_clean.py` (method in `docs/matting.md`).
    ***Check, mandatory:* `landscape/check_rim_brightness.py` — rim excess along the whole ridge below about 2 levels of
    255 — and `landscape/check_ridge_tiles.py` viewed at 100 %.**
18. Composite: pattern in `landscape/compose_v3.py` (stars fade toward the horizon, horizon glow, no dark band).

**Delivery**
19. Layers as separate TIFFs (16-bit and 32-bit) **and** one layered PSD: pattern in `landscape/final_meteor_layers.py`.
    *Check:* the layers recombined equal the final picture (difference at float precision).
20. Leave the final colour grading to the person in Photoshop. Export PNG/JPG (and HDR, `landscape/export_hdr_heic.py`)
    from the file they saved.

## 4. Failures seen in this project, and their causes

| Symptom | Cause | Fix |
|---|---|---|
| Stars smeared far from the reference time, worst in a corner | rotation chain drift + weak lens model of a wide lens | `warp --refine` |
| Lens calibration "converges" but sidereal rate is wrong | focal length and distortion trade off | refine against a second, well-calibrated camera, or rely on residual registration |
| All stars look blue | blue PSF wider than green (chromatic aberration) + too small a photometry aperture | RL re-focus of R/B to G's PSF, recalibrate with a large aperture |
| Patchy background after stacking | frames with different gradients averaged | per-frame background fit before stacking |
| White rim on the mountain | sky segmentation stops 20–30 px before the rock | grow the sky to pixels as bright as the sky next to them; pull the mask in |
| Dark sleeve around every meteor | sky under the meteors built as min(graded picture, plain sky) | use the plain sky layer inside the meteor zone, feathered |
| All meteors equally bright | one stretch applied to pixels | scale each meteor as a whole by a curve on its peak |
| Rectangular hole in a mask | polynomial fit in single precision | fit in float64 |
| Float TIFF looks grey in Photoshop | stretched values stored as if linear | store sRGB-decoded values in the 32-bit file |

## 5. What to report at the end

Frames used and total exposure per layer; the checks above with their numbers; every place where data was invented or
moved (filled sky, joined landscapes, meteors from another camera or another time); and what was not verified.
