**English** · [中文](zh/matting.md)

# Cutting out the mountains, and how to let an agent do it

[← Home](index.md)

This page has two parts. Sections 1–3 describe how the mountains are separated from the sky of the landscape photo: seeded region growing from the top of the frame through low-gradient pixels, constrained by a smooth-surface model of the sky brightness that is refitted as the region grows; a final growth step that carries the cut line up to the rock; and a mask that is pulled in and feathered in the composite. The result is checked with a number, the rim excess along the ridge, which fell from 3–6 levels (of 255) to at most 1 level. Section 4 gives seven working principles for handing this job to an AI coding agent instead of tracing the ridge by hand in Photoshop; each principle comes with its reason and the concrete check that enforces it. Scripts are in `landscape/`.

Notation: the segmentation works at quarter resolution; lengths marked "q-px" are pixels of that grid (1 q-px = 4 px of the canvas). $$G_\sigma * f$$ is a Gaussian blur with standard deviation $$\sigma$$, $$P_q$$ the $$q$$-th percentile.

## 1. The problem

The landscape is a stack of long exposures of snow mountains; the sky comes from another picture. The sky of the landscape photo must be removed so that the new sky shows behind the mountains. Three difficulties:

1. **Snow is as bright as the sky.** Under moonlight a snow slope and the sky have about the same brightness; a threshold cannot separate them.
2. **The edge has almost no tolerance.** Cut too shallow and the mountain carries a rim of the photo's own bright sky — a white edge against the dark star field. Cut too deep and the ridge loses a strip.
3. **Vignetting and gradients.** The sky changes from top to bottom and from centre to corner; there is no single "sky brightness".

The observed symptom that drove most of the work was the second one: a white rim, 20–30 px wide, along the ridge. Its origin is described in step 4 below.

## 2. How the sky is found

`landscape/sky_segment_clean.py`.

The input is the linear ground picture on the canvas. Its mean of R, G, B is reduced to quarter resolution by area averaging ($$L$$), and the segmentation works on the smoothed log brightness and its gradient magnitude:

$$ \ell = G_{1.2} * \ln \max(L,\ 10^{-4}), \qquad \rho = \lVert \nabla \ell \rVert \quad \text{(3 × 3 Sobel)} . $$

*Step 1 — seed and gradient limit.* The top rows of the photo are certainly sky: the seed band $$B_0$$ is 40 q-px high and starts 5 q-px below the first row with photo data. What marks the sky is not that it is bright but that it is *flat*. The gradient limit is taken from the seed itself:

$$ \tau_\rho = 1.6 \cdot P_{99}\!\left( \rho \text{ on } B_0 \right) . $$

*Step 2 — a smooth surface for the sky.* A 2-D polynomial of total degree 3 (10 coefficients) is fitted by least squares to $$\ell$$ on the sky found so far (every 7th pixel, in float64):

$$ m(X, Y) = \sum_{i + j \le 3} c_{ij}\, X^i Y^j, \qquad X = \frac{x}{w} - \frac{1}{2}, \quad Y = \frac{y - y_0}{w} , $$

with $$w$$ the width of the grid and $$y_0$$ the first seed row. A pixel is a sky candidate only if it is flat **and** lies on this surface:

$$ \rho < \tau_\rho \quad \text{and} \quad \lvert \ell - m \rvert < \tau . $$

This is what keeps the snow slopes out: they are flat too, but they do not lie on the sky's smooth surface. Since $$\ell$$ is a natural logarithm, $$\tau = 0.07$$ means a brightness within about 7 % of the model.

*Step 3 — iterate.* In round $$k$$ the candidate set is opened morphologically (2 iterations, removes thin bridges), the seed band is added, and the new sky is the union of the connected components that touch the seed band. The model is then refitted on the larger sky, so it follows the sky down into the valleys. The tolerance $$\tau$$ is 0.05 in the first round, 0.06 in the second and 0.07 afterwards. The loop stops when, after the fourth round, the sky area grows by less than 0.3 % in a round (at most 42 rounds). Three passes follow: dark vignetted corners, where the model is slightly off, get one pass with $$\tau = 0.16$$ (opening 3 iterations), grown from the sky already found; the outermost columns (left 3 % and right 10 % of the width) use the gradient test alone (opening 4 iterations); a morphological closing (3 iterations) removes small gaps.

*Step 4 — carry the line up to the rock (the step that is easy to miss).* The sky found so far stops 20–30 px short of the rock: the gradient is high at the edge, and the opening eats a strip. That strip, left in the ground layer, is the white rim. So the sky grows once more, with a different criterion — no gradient test and no global model, only the brightness of the **sky already found nearby**:

$$ \ell_\mathrm{loc} = \frac{G_8 * (\ell \cdot \mathbb{1}_\mathrm{sky})}{G_8 * \mathbb{1}_\mathrm{sky}}, \qquad \text{sky-like:} \quad \lvert \ell - \ell_\mathrm{loc} \rvert < 0.045 \ \text{ and } \ G_8 * \mathbb{1}_\mathrm{sky} > 0.05 , $$

where $$\mathbb{1}_\mathrm{sky}$$ is 1 on the current sky and 0 elsewhere ($$\sigma$$ = 8 q-px). The sky is dilated by 4 q-px, but only into sky-like pixels; this is done 3 times with a refreshed $$\ell_\mathrm{loc}$$. The sky can therefore advance by at most 12 q-px (48 px) and stops at the rock, which is darker or brighter than the sky beside it by more than the tolerance.

*Step 5 — clean up.* Holes in the sky (stars) are filled; of the non-sky regions only those larger than 2 % of the frame are kept as mountain. The skyline row per column is the first non-sky pixel from the top. Its smooth upper envelope $$r(x)$$ (10th-percentile filter over 75 q-px, Gaussian $$\sigma$$ = 10 q-px) is stored for the compositing.

*In the composite* (`landscape/compose_v3.py`) the binary sky mask is enlarged to full size, and the mountain alpha is

$$ \alpha = G_{1.5} * \operatorname{erode}_E\!\left( 1 - \mathrm{sky} > 0.5 \right) , $$

an erosion with an $$E \times E$$ px square — the mask is **pulled in** by $$(E - 1)/2$$ px — followed by a **feather** of $$\sigma$$ = 1.5 px. A second safeguard acts on the colour: in the band where $$0.01 < \alpha < 0.99$$ (widened by a square of $$E - 4$$ px, blurred with $$\sigma$$ = 1 px) the ground is replaced by the darker of "ground" and "new sky", so a trace of the old sky can never be brighter than the new one. The composite itself is the "over" operator (Porter and Duff 1984), $$C = \alpha D + (1 - \alpha) S$$; see [Landscape and compositing](landscape.md#3-joining-sky-and-mountains).

![the cut line on the landscape](images/16_skyline_overlay.jpg)

*The green line should run along the rock, with no bright gap in between.*

Settings used. All are constants in `landscape/sky_segment_clean.py` unless another place is named.

| Setting | Value | Where set |
|---|---|---|
| Working resolution | 1/4 (`q = 4`) | top of the script |
| Smoothing of the log brightness | Gaussian, $$\sigma$$ = 1.2 q-px | `lg` |
| Seed band | 40 q-px high, 5 q-px below the top of the photo | `seedband`; top row = command-line argument `TOP` |
| Gradient limit $$\tau_\rho$$ | 1.6 × 99th percentile of the gradient in the seed band | `thr` |
| Sky model | polynomial of total degree 3, float64 | `model(deg=3)` |
| Tolerance $$\tau$$ | 0.05, 0.06, then 0.07 (natural log) | loop over `tol` |
| Stop criterion | growth < 0.3 % per round, after round 4 | `prev * 1.003` |
| Corner pass | $$\tau$$ = 0.16 | "last pass" |
| Gradient-only columns | left 3 %, right 10 % of the width | `edgecol` |
| Final growth: tolerance | 0.045 against the local sky ($$\sigma$$ = 8 q-px) | `skyish` |
| Final growth: reach | 3 × 4 q-px = 48 px at most | `binary_dilation(iterations=4)` in `range(3)` |
| Smallest mountain kept | 2 % of the frame | `keepm` |
| Mask pull-in | $$E$$ = 9 → 4 px (default); $$E$$ = 15 → 7 px (Nikon picture) | `compose_v3.py`, environment variable `EDGE` |
| Mask feather | Gaussian, $$\sigma$$ = 1.5 px | `compose_v3.py` |

*How the edge is measured: the rim excess.* `landscape/check_rim_brightness.py` works on the finished 8-bit composite and the mountain mask ($$\alpha > 0.5$$). Let $$I$$ be the mean of the three channels, blurred with $$\sigma$$ = 1.2 px, in levels of 0–255; $$d_\mathrm{in}$$ the distance of a mountain pixel from the edge and $$d_\mathrm{out}$$ that of a sky pixel. The ridge is divided into strips $$j$$ of 60 px width, and in each strip three sets of pixels are compared:

| Set | Definition | Statistic |
|---|---|---|
| rim | $$0 < d_\mathrm{in} \le 5$$ px | $$I_\mathrm{rim} = P_{75}(I)$$ |
| mountain further in | $$14 < d_\mathrm{in} \le 40$$ px | $$I_\mathrm{deep} = P_{75}(I)$$ |
| sky outside | $$3 < d_\mathrm{out} \le 25$$ px | $$I_\mathrm{sky} = \operatorname{median}(I)$$ |

$$ E_j = I_\mathrm{rim} - \max\left( I_\mathrm{deep},\ I_\mathrm{sky} \right) . $$

A strip is skipped if one of the sets has fewer than 30 pixels. $$E_j > 0$$ means that the outermost 5 px of the mountain are brighter than both the sky beside them and the mountain behind them — the signature of a rim of old sky, which a real ridge (edge between a darker and a brighter side) does not produce. The script prints the ten largest $$E_j$$ with their positions and writes 4× enlarged crops of the six worst.

Before and after:

| State of the cut-out | Largest rim excess (levels of 255) |
|---|---|
| Version with a single mountain stack (pull-in 4 px), before the fixes | 3–6 |
| After the fixes (step 4, pull-in 7 px, the two pull-ins of section 3) | ≤ 1 |
| Visibility threshold (by eye, on these pictures) | 2–3 |

Only these two states were measured; the gain of each fix on its own was not.

The approaches that were tried, in the order in which they were written:

| Approach | Script | Why it was not kept, or what it gave |
|---|---|---|
| Brightness threshold | — | cannot work: moonlit snow and sky have about the same brightness (not measured) |
| Sky = pixels through which stars move over 40 frames, edge refined by dynamic programming | `landscape/early_skyline.py`, `landscape/early_skyline2.py` | early attempt on the Sony mountain segment; rim not measured |
| Textured ground against a polynomial sky, edge by dynamic programming, guided-filter alpha, pull-in 1.5 px | `pipeline/landscape_stack.py` (step 6) | still written with every stack; replaced by the method of this page for the composites; reason not recorded, rim not measured |
| No cut-out, the photo's own sky fades into the new sky above the ridge | `landscape/compose_v2.py` | no edge to get wrong, but the photo's own sky stays in the picture; superseded |
| Region growing from a rough skyline given beforehand | `landscape/sky_segment.py` | needs a reliable skyline as input |
| Region growing from the top rows with a refitted sky model (steps 1–3, 5) | `landscape/sky_segment_clean.py`, first state | line stops 20–30 px short of the rock; rim excess 3–6 levels in the single-stack version |
| The same with step 4 and a stronger pull-in (used) | `landscape/sky_segment_clean.py`, `landscape/compose_v3.py` | rim excess ≤ 1 level |

One numerical variant inside the script: the polynomial fit in single precision became unstable and left a rectangular hole in the mask; in float64 the hole is gone.

The measure detects bright rims only; a ridge cut too deep (a strip of mountain lost) gives no signal and must be looked for in the 100 % tiles of `landscape/check_ridge_tiles.py`. The accuracy of the cut line against a hand-traced reference was not measured.

## 3. Joining two mountain stacks

`landscape/nikon_two_ground_merge.py`.

One composite joins two mountain stacks: the front one covers the back one. Here the white rim has another origin. The edge of the front mountain carries the sky of **its own photo**, and where it lies over the snow of the back mountain, that sky shows as a bright band. The darker-of-two rule of section 2 does not help, because behind the edge there is now snow and not the new sky.

Both stacks are prepared on the same canvas and segmented separately (section 2). Of the front stack only the columns left of `XCUT` are used and of its mask only the largest connected region; of the back stack only the columns from `XB` on. The back stack is scaled so that the bright snow of both has the same brightness:

$$ k_B = \frac{P_{97}(L_F \text{ on the front mask})}{P_{97}(L_B \text{ on the back mask})} . $$

The front mask is first eroded by 1 q-px (4 px). Its alpha is then pulled in by a different amount depending on what lies behind it:

$$ \alpha_F = \begin{cases} G_{1.5} * \operatorname{erode}_{17}(M_F) & \text{within 12 px of the back mountain,} \\ G_{1.5} * \operatorname{erode}_{7}(M_F) & \text{elsewhere (against the sky),} \end{cases} $$

i.e. 8 px further inside where it covers the back mountain and 3 px where it meets the sky. The joined ground is $$g = \alpha_F\, g_F + (1 - \alpha_F)\, g_B'$$, where $$g_B'$$ is the back stack inside its mask and, outside it, the two photos' own skies cross-faded over 600 px (this sky is used only for the brightness calibration of the stretch and is never shown). The joined sky mask is the complement of the union of both mountain masks; the skyline envelope is recomputed from it.

Settings used:

| Setting | Value | Where set |
|---|---|---|
| Front stack used left of column | 5200 | argument `XCUT` (`landscape/README.md`) |
| Back stack used from column | 3750 | argument `XB` (`landscape/README.md`) |
| Brightness match | 97th percentile of the brightness inside each mask | `lum`, `kB` |
| Erosion of the front mask at quarter resolution | 1 iteration (4 px) | `binary_erosion(iterations=1)` |
| Pull-in against the sky | 7 × 7 px square = 3 px | `aF` |
| Pull-in over the back mountain | 17 × 17 px square = 8 px | `aF2` |
| Zone "over the back mountain" | back mask dilated by a 25 × 25 px square | `cv2.dilate(aB, …)` |
| Feather | Gaussian, $$\sigma$$ = 1.5 px | `aF`, `aF2` |

Before and after, for the seam:

| Front mask over the back mountain | Outcome |
|---|---|
| Without the extra pull-in | bright band of the front photo's sky on the snow behind; pointed out by the author ("isn't there a white edge at the seam too?"), not measured separately |
| Pulled in 8 px (used) | band gone; largest rim excess of the whole joined picture ≤ 1 level of 255 |

The gain $$k_B$$ is printed by the script and was not recorded. The seam was inspected on 100 % crops; no separate number was measured for it.

## 4. How to let an agent do it

An AI coding agent does not get the cut-out right in one go. What matters is that it can **see for itself what is wrong**, and that "done" is defined by a measurement. Seven principles, each with its reason and the check that enforces it.

**1. Judge at 100 %, never from the whole picture.**
*Reason:* a white rim a few pixels wide is invisible on a picture scaled to one screen.
*Check:* `landscape/check_ridge_tiles.py` tiles 100 % crops (750 × 420 px, three per row) along the whole ridge; suspicious places are then enlarged 4× next to the original ground photo and the cut line.

**2. Define the defect as a number.**
*Reason:* "is there still a white edge?" answered by eye invites wishful thinking.
*Check:* `landscape/check_rim_brightness.py` reports the rim excess $$E_j$$ every 60 px along the ridge (section 2). More than 2–3 levels (of 255) is a visible rim; the script also writes crops of the six worst places.

![the worst rims, found automatically](images/17_rim_check_tiles.jpg)

**3. Measure before and after every change.**
*Reason:* "should be fine now" is a prediction, not a result.
*Check:* the same script on the old and the new composite, both numbers reported. Here: 3–6 levels on the single-stack version, at most 1 after the fix.

**4. Have every intermediate result drawn.**
*Reason:* some faults do not show in the final number, only in a picture of the intermediate state.
*Check:* masks, cut lines and model residuals are saved as overlays on the photo (`sky_segment_clean.py` writes `seg.jpg`, `nikon_two_ground_merge.py` writes `merge.jpg`) and looked at. Found this way:
- the cut line stopping 20–30 px short of the rock (the origin of step 4 in section 2);
- a single-precision polynomial fit that became unstable and left a rectangular hole in the mask (the fit now runs in float64);
- two intermediate files whose names differed only in case (`nkCa` / `nkCA`) overwriting each other on a case-insensitive disk.

**5. Describe the symptom and its place, not the method.**
*Reason:* the person sees where the picture looks wrong; the cause is found faster in the enlarged crops than by guessing a fix.
*Check:* each instruction names a location or a visible effect. The instructions actually given were of the kind "make the transition more natural", "there are still some white edges", "isn't there a white edge at the seam too?".

**6. The person looks at the result at 100 % too.**
*Reason:* a check only finds what it was built to find.
*Check:* the author's own inspection of the delivered layers. The agent's check found no rim on the meteor layers; the remaining fault — a dark sleeve around each meteor in the *sky* layer — was found only after the author said the meteors still looked unclean ([cause and fix](layers.md#how-sky-and-meteors-are-kept-apart)).

**7. Require a list of what was not achieved or not verified.**
*Reason:* invented or unverified parts of a picture are otherwise presented as if they were data.
*Check:* a "known shortcomings" section in the run notes (`landscape/README.md`). For example: about 500 px of sky in the valley is filled, not photographed; possible duplicates among the 45 meteors that were already merged into the graded sky cannot be removed by this procedure.

## 5. Limits

- The method relies on a smooth sky. Clouds, branches reaching into the sky or strong light-pollution streaks break steps 1–2; then another method or a hand-drawn rough skyline is needed (`landscape/sky_segment.py`).
- The mask is computed at quarter resolution, so the edge is accurate to about 4 px; the pull-in and the darker-of-two rule cover the rest. The pull-in removes a strip of real mountain of the same width.
- Where the ridge itself is snow facing away from the moon, snow and sky hardly differ, and the line may bite slightly into the snow.
- The tolerances (0.05–0.07, 0.16, 0.045) were set on these pictures. Their sensitivity was not measured, and no other data set was tried.
- The rim excess was measured on the 8-bit composite after the stretch; it depends on the stretch and on the brightness of the new sky.

## Sources

- Adams, R., Bischof, L. (1994). Seeded region growing. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 16(6), 641–647.
- Porter, T., Duff, T. (1984). Compositing digital images. *Computer Graphics (Proceedings of SIGGRAPH '84)*, 18(3), 253–259.
