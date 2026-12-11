# Geminids 2025 — sky, meteors and mountains, processed in Python

Night of 13/14 December 2025, two cameras on fixed tripods. A complete Python pipeline from RAW frames to a layered
Photoshop file with sky, meteors, meteor glow and landscape on separate layers.
Everything is done in **32-bit float, linear data**, with one common stretch at the end; every step can be re-run on its own.
**Photoshop is only opened at the very end**, on the finished layered file.

- **Camera 1**: Nikon D600 (astro-modified), 35 mm at f/1.8, ISO 1600, 8 s frames — the picture shown here
- **Camera 2**: Sony A7C II, 16 mm at f/2.8, ISO 3200, 15 s frames — wider view; its meteors are projected into the Nikon picture
- This repository holds **code and small comparison images only**, no raw data.

Website: <https://wang-zhiping.github.io/geminids-2025-processing/> ([中文版](https://wang-zhiping.github.io/geminids-2025-processing/zh/)) · 中文说明: [README_zh.md](README_zh.md)

![Nikon view, 77 meteors](docs/images/11_final_nikon.jpg)

*Nikon view: 77 meteors over mountains taken by the Nikon itself. Sky, meteors and landscape were processed separately
and composited.*

> Paths in the code are written as `/data/meteor_work` (work data) and `/data/raw` (RAW frames), or as an external-disk
> mount point in `landscape/`. Change them to your own.

## Layout

| Folder | Content |
|---|---|
| `pipeline/` | Main scripts: preprocessing, alignment and stacking, colour calibration, background, star reduction, meteors |
| `research/meteor_review/` | Meteor detection, manual review, comparison with MetDetPy, extraction and relocation |
| `research/final_layers/` | Export of the final layers for Photoshop |
| `landscape/` | Landscape: cutting out the mountains, joining two mountain stacks, compositing, layered PSD (steps in `landscape/README.md`, in Chinese) |
| `docs/` | Website (GitHub Pages) and the English baseline description `docs/BASELINE_en.md` |
| `tools/make_readme_images.py` | Builds the comparison images |

Install: `pip install -r requirements.txt` (Python 3.11).

## Pipeline

```
RAW ─► 1 preprocess ─► 2 align + stack ─► 3 star colour + background ─► 5 star reduction ─┐
                                                                                                       ├─► layered PSD
RAW ─► 6 meteor detection ─► 7 review ─► 8 meteor extraction + projection ─────────────────────────────┤
ground frames ─► stack ─► cut out the mountains ─► composite ────────────────────────────────────────────┘
```

| # | Step | Method | Scripts |
|---|---|---|---|
| 1 | Preprocess | hot-pixel table, flat (vignetting) model from the night sky itself, lens distortion calibration | `sky_stack.py`, `flat_model.py`, `sony_vignette.py`, `calibrate_lens.py` |
| 2 | Align + stack | per-frame rotation matrix from star matching (celestial coordinates), Lanczos-4 resampling, 2nd-order background per frame, winsorized σ-clip weighted stack | `sky_stack.py` |
| 3 | Star colour + background | white point from the median of 7919 stars; grid samples + 4th-order polynomial surface for the light-pollution gradient | `star_color.py`, `bg_extract.py` |
| 5 | Star reduction | background from two 5×5 medians, stars = image − background, grey erosion of the stars | `star_reduce.py` |
| 6 | Meteor detection | frame difference + Hough lines + radiant geometry test + same-track test on neighbouring frames + kNN | `detect_meteors.py`, `research/meteor_review/` |
| 7 | Review / cross-check | tick-box review page; the open-source YOLOv5 model MetDetPy as a second opinion | `sheet.py`, `cmp_metdet.py` |
| 8 | Meteor extraction + projection | meteor frame minus the median of aligned neighbours; projected by celestial coordinates to the reference time | `meteor_layer.py`, `new_meteors.py`, `relocate.py` |
| 9 | Stretch + export | shared black point and span, `asinh(30x)/asinh(30)`; jpg, 16-bit (PS) and 32-bit (linear) | `export_look.py`, `deliver_look.py` |
| 10 | Landscape + layers | sky/mountain segmentation, compositing, sky / meteors / glow / ground as separate layers | `landscape/` |

## Some numbers

- Stack: 602 Sony frames (22:51–01:34), 535 per pixel on average; reference time 23:02.
- Alignment: 3-D rotation per frame including lens distortion; frames without a solution are interpolated with the sidereal
  rotation (−15.041°/h), error 0.02–0.18°.
- Star colour gains: R 1.458, G 1, B 0.821.
- Meteor detection on Geminids: precision 0.92, recall 0.99 (MetDetPy: 0.68 / 0.90); 77 of 88 new candidates confirmed by eye.
- True-position meteor layer: 142 meteors (Sony 55 + Nikon 87). The two camera clocks differ by 3508 s.

![single frame vs stack](docs/images/01_single_vs_stack.jpg)
![meteors](docs/images/05_meteors.jpg)

More comparison images and the reasoning behind each step are in [README_zh.md](README_zh.md) (Chinese) and
[docs/BASELINE_en.md](docs/BASELINE_en.md).

**For AI agents:** start with [AGENTS.md](AGENTS.md) — how to apply this pipeline to another shoot.

## Write-ups (also on the website)

- [Summary in numbers](docs/summary.md): cameras, settings, total exposure time
- [The sky pipeline, step by step](docs/pipeline.md): RAW development, vignetting, camera model, alignment, stacking, RL de-blue
- [Meteors](docs/meteors.md): detection, cutting out, brightness curve, cleaning, glow
- [Landscape and compositing](docs/landscape.md): ground stack, joining sky and mountains, tone
- [Cutting out the mountains, and how to let an AI agent do it](docs/matting.md)
- [The layered output: Photoshop only at the end](docs/layers.md)

## Honest notes

- The colour grading of the sky was first done by hand in Photoshop. `landscape/ps_adjust_fit.py` measures those curves and
  the scripts apply them, so a re-run needs no Photoshop — but the look was decided by a person, not by an algorithm.
- The landscape of the Nikon composite is processed: stacked, cut out and joined, and about 500 px of sky inside the valley
  is filled with star texture borrowed from higher up.
- Much of the landscape and layer code was written with an AI coding agent, checked on 100 % crops.

## Data sources

- [MetDetPy](https://github.com/LilacMeteorObservatory/MetDetPy) by LilacMeteorObservatory - open-source meteor detection
  (MPL-2.0), used only as a second opinion; called, not included. Only its JSON output is read by
  `research/meteor_review/cmp_metdet.py`. The exact MetDetPy version used was not recorded. The comparison is on this one
  night with a hand-chosen hit rule, so it is not a general benchmark of MetDetPy.

## License

Code: MIT (see `LICENSE`). The photographs and results are not part of the repository, except for small preview images used
as illustration; they remain © the author.
