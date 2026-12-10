# Geminids 2025: sky, meteors and mountains

Night of 13/14 December 2025, two cameras on fixed tripods. From RAW frames to the final layered Photoshop file,
everything is processed in Python. **Photoshop is only opened at the very end.**

![Sony wide view](images/10_final_sony.jpg)

*Sony 16 mm wide view: sky (with Hα from a modified Nikon) + meteors + snow mountains.*

![Nikon view](images/11_final_nikon.jpg)

*Nikon view: 77 meteors over two mountain stacks taken by the Nikon itself. The two stacks face different directions;
joined together they are not a real panorama.*

## What is in here

| Part | Content | Read |
|---|---|---|
| Sky | preprocessing, alignment and stacking, star colour, background, Hα blend, star reduction | [repository README](https://github.com/Wang-Zhiping/geminids-2025-processing) |
| Meteors | detection, review, extraction, projection into the other camera's view, de-duplication | same |
| Landscape | cutting out the mountains, joining two stacks, compositing | [Cutting out the mountains](matting.md) |
| Output | sky / meteors / glow / ground as layers of one PSD | [Layered output](layers.md) |

## Two write-ups

- **[Cutting out the mountains, and how to let an agent do it](matting.md)** — separating snow from a sky of the same
  brightness, where white edges come from, and how to make an AI agent find and fix them itself.
- **[Layered output: Photoshop only at the end](layers.md)** — what the delivered PSD contains, how sky and meteors are kept
  apart, and how the brightness curve of the meteors was chosen.

## Honest notes

- The colour grading of the sky was first made by hand in Photoshop; Python measures those curves and applies them. A re-run
  needs no Photoshop, but the look was a person's decision.
- About 500 px of sky inside the valley of the Nikon picture is filled with star texture borrowed from higher up.
- Of the 77 meteors in the Nikon picture, 22 were recorded by the Sony and projected into the Nikon view by star alignment.
- The repository holds code and small illustrations only, no raw data.
