**English** · [中文](zh/index.md)

# Geminids 2025: sky, meteors and mountains

Night of 13/14 December 2025, two cameras on fixed tripods. From RAW frames to the final layered Photoshop file,
everything is processed in Python. **Photoshop is only opened at the very end.**

![Nikon view](images/11_final_nikon.jpg)

*Nikon view: 77 meteors over mountains taken by the Nikon itself. Sky, meteors and landscape were processed separately
and composited.*

## Read

| Page | What it covers |
|---|---|
| **[Summary in numbers](summary.md)** | cameras and settings, how many frames, total exposure time, how many meteors |
| **[The sky pipeline, step by step](pipeline.md)** | RAW development, hot pixels, vignetting from the night sky itself, the camera model, lens calibration from the stars, alignment, stacking, colour, background, Richardson–Lucy against blue star rings, star reduction |
| **[Meteors](meteors.md)** | detection and review, how a meteor is cut out of its frame, the brightness curve, cleaning each trail, the glow — and what did not work |
| **[Landscape and compositing](landscape.md)** | stacking the ground, cutting out the mountains, joining them to the sky (fading stars, horizon glow), tone of the mountains, what was left to Photoshop |
| **[Cutting out the mountains, and how to let an agent do it](matting.md)** | the segmentation in detail, where white edges come from, and how to make an AI agent find and fix them itself |
| **[Layered output](layers.md)** | what the delivered PSD contains; Photoshop only at the very end |

Code: [github.com/Wang-Zhiping/geminids-2025-processing](https://github.com/Wang-Zhiping/geminids-2025-processing)

For AI agents: [AGENTS.md](https://github.com/Wang-Zhiping/geminids-2025-processing/blob/main/AGENTS.md) — how to apply this pipeline to another shoot.

## Honest notes

- The colour grading of the sky was first made by hand in Photoshop; Python measures those curves and applies them. A re-run
  needs no Photoshop, but the look was a person's decision.
- About 500 px of sky inside the valley of the Nikon picture is filled with star texture borrowed from higher up.
- Of the 77 meteors in the Nikon picture, 22 were recorded by the Sony and projected into the Nikon view by star alignment.
- The repository holds code and small illustrations only, no raw data.
