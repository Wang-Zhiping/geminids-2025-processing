**English** · [中文](zh/summary.md)

# Summary in numbers

[← Home](index.md) · [Sky pipeline](pipeline.md) · [Meteors](meteors.md) · [Landscape and compositing](landscape.md)

Geminid meteor shower, night of 13/14 December 2025. Two cameras on fixed tripods, no tracking mount.
All numbers below are read from the frames' EXIF data and the stack logs.

![Nikon view, 77 meteors](images/11_final_nikon.jpg)

## Cameras and settings

| | Camera 1 | Camera 2 |
|---|---|---|
| Body | **Nikon D600**, astro-modified | **Sony A7C II** |
| Lens | 35 mm at f/1.8 | 16 mm at f/2.8 |
| ISO | 1600 | 3200 |
| Exposure per frame | 8 s | 15 s |
| Mount | fixed tripod | fixed tripod |
| Night frames taken | 2013 | 2700 |
| First – last frame | 21:18 – 04:46 | 17:14 – 06:24 |
| Shutter open in total | 4 h 27 min | 9 h 40 min |

Both cameras together: **4713 frames, 14 h 07 min** of exposure.

## What went into the picture above

| Part | Frames | Time of night | Exposure |
|---|---|---|---|
| Sky | 451 × 8 s (Nikon) | 02:42 – 04:04 | **1 h 00 min** |
| Mountains, left | 113 × 8 s (Nikon) | 04:28 – 04:44 | 15 min |
| Mountains, right | 632 × 8 s (Nikon) | 21:18 – 22:52 | 1 h 24 min |
| **Stacked in total** | **1196 frames** | | **2 h 39 min** |
| Meteors | 77 single frames | whole night | 8 s or 15 s each |

- The sky is registered on the stars and stacked with σ-clipping; on the widened canvas each pixel is covered by a median
  of 251 frames (about 33 min).
- The mountains are stacked without registration (the ground does not move), on the Bayer mosaic, before demosaicing.
- Final canvas: 6750 × 4956 px.

## Meteors

| | |
|---|---|
| Meteors in the picture | **77** |
| … recorded by the Nikon | 55 |
| … recorded by the Sony and projected into the Nikon view | 22 |
| Brightness range (peak, faintest to brightest) | about 50× |
| Detection, checked against a manual review | precision 0.92, recall 0.99 |

Every meteor is placed where it was **relative to the stars** in its own frame. Meteors seen by both cameras are kept once.
The two camera clocks differ by 3508 s (found from meteors seen by both).

## Calibration, measured from the night's own frames

| | Nikon D600 + 35 mm | Sony A7C II + 16 mm |
|---|---|---|
| Vignetting, corner relative to centre | 31 % | 30 % |
| Lens distortion k1 / k2 | −0.044 / +0.005 | −0.095 / +0.030 |
| Star position error after alignment | 0.16 px (median) | 0.5–0.8 px (median, after residual registration) |
| Star PSF σ, R / G / B | 1.12 / 0.97 / 1.56 px | — |

No dark frames, no flat frames and no calibration target were used: hot pixels, vignetting and lens distortion all come
from the light frames themselves ([how](pipeline.md)).

## What kind of picture this is

- All light in the picture was recorded that night from the same tripod position with these two cameras.
- It is a composite: the sky, the two mountain stacks and the meteors are from **different times of the night**. The landscape
  is processed (stacked, cut out, joined); about 500 px of sky inside the valley is filled with star texture borrowed from
  higher up.
- The meteors are a whole night's worth, shown together.
- The processing code was written with an AI coding agent and checked on 100 % crops; the photographs, the choice of what
  to show and the final colour grading in Photoshop are the author's.
