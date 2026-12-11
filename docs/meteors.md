# Meteors: finding them, cutting them out, making them look right

The sky stack rejects meteors on purpose; they come back as a separate layer on black, added on top of the sky (Linear Dodge). This page describes the path of a meteor from detection to the final layer. A frame-difference detector with a line search produced 891 candidates in the two cameras. Two geometric tests (distance of the track's great circle from the Geminid radiant; continuation of the same track in neighbouring frames) and a distance-weighted 5-nearest-neighbour classifier on 12 features, built on 113 labelled candidates, reduced the 778 unlabelled ones to 88, of which a person confirmed 77 on a review page. Each confirmed meteor is extracted as its frame minus the median of star-registered neighbouring frames, resampled to its position relative to the stars, scaled as a whole so that its peak follows a designed brightness curve, reduced to a thin core along its axis, and given a glow built from four Gaussians. The page states each algorithm with its parameters as they are set in the code, the figures that were measured, and what was not measured. It also records what did **not** work.

Notation used throughout: angles in degrees, lengths in pixels (px) of the image named in the text, $$G_\sigma * X$$ the convolution of an image $$X$$ with a Gaussian of standard deviation $$\sigma$$, and $$\operatorname{clip}(x, a, b) = \min(\max(x, a), b)$$.

## 1. Detection

`pipeline/detect_meteors.py`, `research/meteor_review/`.

**What has to be separated.** A fixed-tripod sequence contains meteors, aircraft, satellites, and edges of clouds and of the ground that change from frame to frame. All of them appear as new light in a difference of frames. Only shower meteors are wanted, and no candidate may enter the picture unreviewed.

**How it is done.** Five steps; steps 1–4 only produce **candidates**, step 5 decides.

1. **Candidates.** Each frame is compared with its neighbours, so that only *new* light remains; the result is thresholded and searched for long thin streaks. The repository contains two implementations:
   - `pipeline/detect_meteors.py` (general tool, works on the RAW data binned 2×2 and downscaled by 2, total factor 4, high-passed with a Gaussian of σ = 20 px). The neighbours (±2 frames) are shifted onto the frame by phase correlation inside the sky mask, their pixel-wise maximum is dilated with a 5×5 ellipse and subtracted: $$D = F - \operatorname{dilate}\big(\max_j N_j\big)$$. Streaks are found by hysteresis thresholding (seed 5 σ, grow 3 σ, σ a robust noise estimate from the median absolute deviation) and a principal-axis fit of each connected component; a component is kept if its length is at least 18 px (downscaled) and its length-to-width ratio at least 5. This implementation does not use a Hough transform.
   - `research/meteor_review/rescan.py` and `rescan_nikon.py` (the scan that produced the candidates of this run; works on the embedded JPEG preview of each RAW file, reduced to 1600 px width). Here $$D = G_1 * \big(F - \operatorname{median}_j N_j\big)$$ with the unshifted neighbours ±2 frames; pixels above 4 σ are kept, a 2×2 morphological opening removes single pixels, and a probabilistic Hough transform (Duda & Hart 1972; Matas et al. 2000) finds line segments. The longest segment of a frame is its candidate, so a frame yields at most one candidate.

   | | `detect_meteors.py` | `rescan.py` / `rescan_nikon.py` (used for this run) |
   |---|---|---|
   | Input | RAW, reduced by 4 | embedded preview, 1600 px wide |
   | Reference | maximum of the neighbours ±2, shifted by phase correlation, dilated 5×5 | median of the neighbours ±2, not shifted |
   | Threshold | seed 5 σ, grow 3 σ (hysteresis) | 4 σ, then 2×2 opening |
   | Line search | principal axis of each connected component | probabilistic Hough transform |
   | Shortest streak | 18 px (reduced image), length/width ≥ 5 | 35 px (preview) |
   | Candidates per frame | all components that pass | the longest segment only |
   | Candidates in this run | not recorded | 891 (both cameras) |

   The two were not run against each other on the same frames; no comparison of their precision or recall was measured.

2. **Radiant test.** A shower meteor lies on a great circle through the radiant; see the definition of the radiant miss below. The circle must pass close to the Geminid radiant (RA 112.3°, Dec +32.5°, as set in the code), and the radiant must not lie between the two ends of the streak.
3. **Same-track test.** A satellite or an aircraft continues from frame to frame along the same great circle; a meteor does not.
4. **kNN classifier** on 12 features (next subsection).
5. **Manual review** on a tick-box page that shows the frame and the difference side by side: 77 of 88 new candidates confirmed.

*Radiant miss.* Let $$\mathbf{x}_1, \mathbf{x}_2$$ be the two end points of the streak in pixels. The camera model of the [sky pipeline](pipeline.md) turns each into a unit vector $$\mathbf{v}(\mathbf{x}_i)$$ in the camera frame. With $$\mathsf{R}_k$$ the rotation of the keyframe nearest in time, $$\mathsf{C}$$ the fixed rotation from the rotation chain to celestial coordinates, and $$\mathsf{R}_z$$ a rotation about the celestial pole by the sidereal angle elapsed since the keyframe,

$$\mathbf{c}_i = \mathsf{R}_z(\omega\,\Delta t)\;\mathsf{C}\,\mathsf{R}_k\,\mathbf{v}(\mathbf{x}_i), \qquad \omega = 15.041\ {}^\circ/\mathrm{h},\quad \Delta t = t_\text{frame} - t_k .$$

The great circle through the two end points has the unit normal $$\mathbf{n}$$, and the radiant at right ascension $$\alpha_R$$ and declination $$\delta_R$$ has the direction $$\mathbf{r}$$:

$$\mathbf{n} = \frac{\mathbf{c}_1 \times \mathbf{c}_2}{\lVert \mathbf{c}_1 \times \mathbf{c}_2 \rVert}, \qquad \mathbf{r} = (\cos\delta_R\cos\alpha_R,\ \cos\delta_R\sin\alpha_R,\ \sin\delta_R) .$$

The **radiant miss** is the angular distance of the radiant from that great circle,

$$\delta = \arcsin \lvert \mathbf{n}\cdot\mathbf{r} \rvert .$$

It is 0° for a track that points exactly at (or away from) the radiant. The streak has no measured direction of flight, so $$\delta$$ alone cannot exclude a track that passes *through* the radiant. With $$d_i = \arccos(\mathbf{c}_i\cdot\mathbf{r})$$ the distances of the two ends from the radiant and $$\ell = \arccos(\mathbf{c}_1\cdot\mathbf{c}_2)$$ the angular length of the streak, the radiant lies between the ends if

$$B = \big[\ \lvert d_1 + d_2 - \ell \rvert < 0.5^\circ\ \big] .$$

*Same-track test.* Let $$\mathbf{n}_i$$ be the normal of the candidate in frame $$i$$ of one camera. The candidate is flagged as a continuing track if a neighbouring frame of the same camera holds a candidate on the same great circle:

$$A = \big[\ \exists\, j \in \{-2,-1,1,2\}:\ \arccos \lvert \mathbf{n}_i\cdot\mathbf{n}_{i+j} \rvert < 1^\circ\ \big] .$$

*Radiant rule.* A candidate passes the rule if

$$\rho = \big[\ \delta < 2.5^\circ\ \big] \wedge \neg B \wedge \neg A .$$

**Settings used.**

| Parameter | Value | Where set |
|---|---|---|
| Radiant | RA 112.3°, Dec +32.5° | `features.py`, `rescan_nikon.py`, `new_meteors.py`, `relocate.py` |
| Sidereal rate $$\omega$$ | 15.041 °/h | `features.py`, `rescan_nikon.py`, `newR.py` |
| Scan image | embedded preview, 1600 px wide | `rescan.py`, `rescan_nikon.py` |
| Neighbours for the difference | ±2 frames, median (Nikon: up to 4 of ±3 with the same exposure, within 180 s) | `rescan.py`, `rescan_nikon.py` |
| Smoothing, threshold | $$\sigma$$ = 1 px, 4 σ (median absolute deviation × 1.4826) | same |
| Morphological opening | 2×2 px | same |
| Hough transform | ρ step 1 px, θ step 1°, votes ≥ 25, length ≥ 35 px, gap ≤ 4 px | same (`cv2.HoughLinesP`) |
| Radiant miss, limit in the rule | 2.5° | `knn.py` |
| Radiant miss, limit for the first Nikon list and before extraction | 3° | `rescan_nikon.py`, `new_meteors.py` |
| Radiant between the ends, tolerance | 0.5° | `features.py` |
| Same track, frames and tolerance | ±1, ±2 frames; normals within 1° | `knn.py` |
| `detect_meteors.py` defaults | `--k 5`, `--min-len 18`, `--min-ratio 5`, `--nb 2`; same track: ±1 frame, direction within 4°, less than 8 px across | `detect_meteors.py` |

**What came out.** The scan produced **891 candidates** in the two cameras. The counts after each test are given in the next subsection.

**What it does not solve.** The scan keeps one segment per frame, so a second meteor in the same frame is not a separate candidate. The 2×2 opening removes lines 1 px wide in the 1600 px preview; three thin meteors were lost this way (see the comparison with MetDetPy below). The radiant miss depends on the lens model and on the rotation chain; its error was not measured separately. The limits 2.5° and 3° were set by hand, not fitted.

### The kNN classifier

`research/meteor_review/features.py`, `knn.py`.

**Why a classifier on top of the rule.** The two geometric tests use three numbers. A streak has more measurable properties (brightness profile, width, gaps), and 113 of the 891 candidates already had a label from an earlier manual pass: 63 meteors, 50 not meteors (aircraft, satellites, edges). The question is whether these labels separate the remaining 778 candidates better than the rule does.

**How it is done.** A distance-weighted nearest-neighbour vote (Cover & Hart 1967; Dudani 1976). There is no neural network and nothing is trained in the usual sense; the 113 labelled candidates are the whole reference set.

Each candidate has a feature vector $$\mathbf{x} \in \mathbb{R}^{12}$$. Two features are capped first (radiant miss at 20°, distance from the radiant at 90°). Each feature $$f$$ is standardised with the mean $$\mu_f$$ and standard deviation $$s_f$$ of the 113 labelled candidates and multiplied by a weight $$w_f$$:

$$z_f = w_f\,\frac{x_f - \mu_f}{s_f}, \qquad w_f = \begin{cases} 3 & \text{radiant miss} \\ 2 & \text{same track in a neighbouring frame} \\ 2 & \text{seen by the other camera} \\ 1 & \text{the other nine features.} \end{cases}$$

For a query $$\mathbf{z}$$, let $$d_j = \lVert \mathbf{z} - \mathbf{z}_j \rVert_2$$ be the Euclidean distance to the labelled candidate $$j$$ with label $$y_j \in \{0, 1\}$$ (1 = meteor), and $$N_5$$ the set of the $$k = 5$$ nearest labelled candidates. The score is the inverse-distance-weighted share of meteors among them:

$$s(\mathbf{z}) = \frac{\sum_{j \in N_5} y_j / (d_j + \varepsilon)}{\sum_{j \in N_5} 1 / (d_j + \varepsilon)}, \qquad \varepsilon = 10^{-6} .$$

A candidate is called a meteor by the classifier if $$s \ge 0.5$$.

The 12 features. The photometric ones are measured on the 1600 px preview, in the difference of the frame and the median of its neighbours ±1, along the segment found by the scan (profile sampled from −15 % to +115 % of its length).

| Feature (name in the code) | Weight | Definition | Why |
|---|---|---|---|
| radiant miss (`off`) | 3 | $$\delta$$ above, capped at 20° | a shower meteor points back to the radiant |
| same track in a neighbouring frame (`adjacent`) | 2 | $$A$$ above | an aircraft or satellite continues, a meteor does not |
| seen by the other camera at the same time (`cross`) | 2 | exposures overlap within 3 s after the clock correction of 3508 s, and the two normals agree within 2.0° | a real event in the sky, not a sensor artefact |
| radiant between the two ends (`between`) | 1 | $$B$$ above | a meteor cannot cross its own radiant |
| distance from the radiant (`rdist`) | 1 | $$\min(d_1, d_2)$$, capped at 90° | meteors near the radiant are short |
| angular length (`len_deg`) | 1 | $$\ell$$ above | same |
| signal-to-noise (`snr`) | 1 | median of the profile on the segment divided by the robust noise of the difference image | |
| width (`width`) | 1 | number of samples above half maximum in the mean cross-section (±6 px) | |
| brightness variation (`cv`) | 1 | standard deviation of the profile divided by its mean | a meteor brightens and fades; a satellite is uniform |
| position of the peak (`central`) | 1 | distance of the profile maximum (smoothed, σ = 3 samples) from the middle, as a fraction of the length | same |
| gaps (`gaps`) | 1 | share of profile samples below 0.3 × the median | aircraft lights blink |
| shape of the ends (`ends`) | 1 | mean of the first and last sixth of the profile divided by the mean of the whole | meteors taper |

**Settings used.**

| Parameter | Value | Where set |
|---|---|---|
| Number of neighbours $$k$$ | 5 (3 and 7 also evaluated) | `knn.py` |
| Feature weights | 3 / 2 / 2, others 1 | `knn.py` (`W`) |
| Standardisation | mean and standard deviation of the labelled candidates | `knn.py` |
| Caps | radiant miss 20°, distance from the radiant 90° | `knn.py` |
| Score threshold | 0.5 (0.3 also evaluated) | `knn.py` |
| Camera clock difference | 3508 s (Nikon minus Sony) | `knn.py` (`ts`) |

![kNN: every candidate](images/20_knn.png)

*Left: each dot is a candidate. Blue = labelled meteor, orange cross = labelled non-meteor, grey = not yet labelled. Labelled meteors sit at a small radiant miss and a high score. Right: the 12 features projected onto their two main axes; the unlabelled candidates are coloured by their score. Green rings: the 77 candidates a person later confirmed as meteors on the review page; red squares: the 11 that were rejected there. All 88 lie in the corner the two tests select; the rejected ones cannot be told apart from the confirmed ones by these features, which is why a person looks at them.*

**How it was checked.** With TP the number of labelled meteors that a method accepts, FP the number of labelled non-meteors it accepts and FN the number of labelled meteors it rejects,

$$\text{precision} = \frac{TP}{TP + FP}, \qquad \text{recall} = \frac{TP}{TP + FN} .$$

For the classifier the figures were obtained by the leave-one-out method: each of the 113 labelled candidates in turn is removed from the reference set, scored from the other 112, and compared with its label. (The standardisation constants $$\mu_f, s_f$$ are not recomputed for each left-out candidate.) The radiant rule has no reference set, so it is evaluated directly on the same 113 candidates.

| | precision | recall |
|---|---|---|
| kNN alone (score ≥ 0.5), leave-one-out | 0.84 | 0.90 |
| radiant rule alone (miss < 2.5°, radiant not between the ends, no same track next door) | 0.95 | 0.89 |

`knn.py` also prints the leave-one-out figures for $$k$$ = 3 and 7 and for a threshold of 0.3; those values were not recorded, only the choice $$k$$ = 5, threshold 0.5.

Neither is good enough alone, and they fail on different cases, so a candidate must pass **both**: $$s \ge 0.5$$ and $$\rho$$. Of the 778 unlabelled candidates, 195 had a kNN score ≥ 0.5, 89 passed the radiant rule, and **88 passed both**. These 88 went to the review page below.

Why kNN and not a larger model: there are only about a hundred labelled examples. A method that only compares with the nearest known cases has no fitted parameters apart from the hand-set weights, and its answer can be explained by showing those five neighbours.

**What it does not solve.** The reference set is small (113) and comes from one night and two cameras. The weights 3/2/2, $$k$$ and the threshold were chosen by hand with the same 113 candidates in view, so the leave-one-out figures are not an independent test. No confidence intervals were computed. The combined test (both conditions) was not evaluated by leave-one-out on the labelled set; its quality is known only from the review: 77 of the 88 accepted candidates were confirmed (0.875). How many meteors lie among the 690 unlabelled candidates that did not pass both tests was not measured, apart from the comparison with MetDetPy below.

### How the meteors were selected

**Why a person decides.** The 88 candidates that pass both tests still contain non-meteors that the features cannot separate (red squares in the figure above). A person decides.

**How it is done.** The code never decides alone that something is a meteor. `research/meteor_review/sheet.py` renders one pair of images per candidate (argument `new`: unlabelled, $$s \ge 0.5$$ and rule passed; argument `gray`: unlabelled, the two tests disagree and the radiant miss is below 4°). The pairs are shown on a review page, a plain HTML file opened in the browser. The script that wraps the images into the HTML page is not part of the repository.

![the review page](images/19_review_page.jpg)

- One card per candidate. **Left: the frame itself. Right: the frame minus the median of its neighbours** (±1, ±2 frames), where stars cancel and only new light is left. A real meteor is a clean line in both; an aircraft shows dots or a double line, a satellite has a uniform brightness and no taper, a cloud edge is fuzzy.
- Under each card: frame name, time, camera, how far the track misses the radiant (degrees), and the classifier score.
- Every card has a tick box, ticked by default. Un-tick what is not a meteor. Cards the program itself was unsure about are outlined with a dashed yellow frame and start un-ticked.
- "Done" writes the list of accepted frames as text, which goes back into the pipeline (stored as `label_user` in the feature file).

**What came out.** 88 new candidates, 10 flagged as unsure, **77 confirmed** by eye, 11 rejected.

The counts at every stage, from the scan to the picture:

| Stage | Count | Left out |
|---|---|---|
| Candidates from the scan, both cameras | 891 | — |
| … already labelled in the earlier manual pass | 113 (63 meteors, 50 not) | — |
| … unlabelled | 778 | — |
| Unlabelled with kNN score ≥ 0.5 | 195 | 583 |
| Unlabelled that pass the radiant rule | 89 | 689 |
| Unlabelled that pass both → review page | 88 | 690 |
| … flagged as unsure by the program (start un-ticked) | 10 | — |
| Confirmed by eye | 77 | 11 rejected |
| Found only by MetDetPy and added | 3 | 1 sporadic (28° from the radiant) |
| Additional meteors that fall inside the Nikon view | 89 | — |
| … already in the existing Nikon layer | 48 | — |
| … too close to an existing meteor | 9 | — |
| … added to the Nikon picture | 32 | — |
| Nikon picture: existing layer + added | 45 + 32 = 77 | — |

The split of the 891 candidates between the two cameras, and the number of candidates removed by the second radiant test and by the cross-camera duplicate test before extraction, are printed by the scripts but were not recorded.

After that, three further selections, each by a stated rule rather than by taste:

1. **Shower members only.** Before extraction the radiant test is applied again (miss ≤ 3°, radiant not between the ends; `new_meteors.py`). Two Nikon frames whose track does not point back to the radiant were dropped as sporadic meteors (`NKO_5936`, `NKO_7387`; `DEFAULT_DROP` in `pipeline/meteor_layer.py`).
2. **No duplicates.** A meteor recorded by both cameras, or by overlapping frames, is kept once. The rule for the Nikon picture (`landscape/nikon_extra_meteors_3_dedup.py`) works on the picture itself. Each meteor is described by its brightness-weighted centroid $$\mathbf{c}$$, unit direction $$\mathbf{u}$$ and extent $$[t_0, t_1]$$ along $$\mathbf{u}$$ (2nd to 98th percentile). Two meteors $$a, b$$ are the same if all three conditions hold:

   $$\arccos \lvert \mathbf{u}_a\cdot\mathbf{u}_b \rvert \le 4^\circ, \qquad p_{ab} < 70\ \text{px}, \qquad \frac{o_{ab}}{\min(\ell_a, \ell_b)} > 0.3 ,$$

   where $$p_{ab}$$ is the distance of the centroid of $$b$$ from the line of $$a$$, $$o_{ab}$$ the length of the overlap of the two extents measured along $$\mathbf{u}_a$$, and $$\ell = t_1 - t_0$$. Among the new meteors, two recorded within 25 s of each other also count as the same with wider limits (10°, 400 px). Near-parallel meteors (within 6°) closer than 160 px to an existing or an already chosen one, with the same overlap condition, were also left out, because they read as a double image (`nikon_extra_meteors_4_build.py`). Brighter meteors are chosen first.
3. **Inside the frame and above the mountains.** A meteor is used only if enough of its light falls on sky, not behind the ridge: in `landscape/sony_meteor_brightness_variants.py` a piece is used if at least 20 % of its flux lies outside the ground mask.

| Parameter | Value | Where set |
|---|---|---|
| Same meteor: direction, distance across, overlap | 4°, 70 px, 30 % | `nikon_extra_meteors_3_dedup.py` (`same`) |
| Same meteor among new ones, close in time | 25 s, 10°, 400 px, 30 % | same |
| Too close to another meteor | 6°, 160 px, 30 % | `nikon_extra_meteors_4_build.py` |
| Overlap check when projecting into the Nikon view | more than 50 % of the piece's core (above 0.3 × its maximum) lies on the existing layer (dilated 15×15 px, level > 0.02) | `nikon_extra_meteors_1_project.py` |
| Share of flux on sky | ≥ 20 % | `sony_meteor_brightness_variants.py` |

For the picture shown on this site: 89 additional meteors fell inside the Nikon view, 48 were already there, 9 were too close to an existing one, 32 were added. With the 45 of the existing layer that gives 77 in total.

**Cross-check with [MetDetPy](https://github.com/LilacMeteorObservatory/MetDetPy)** (open-source YOLOv5 detector by LilacMeteorObservatory, MPL-2.0; called but not included, only its JSON output is read; the exact version used was not recorded). This is a comparison on one night with a hand-chosen hit rule, not a general benchmark of MetDetPy. `research/meteor_review/cmp_metdet.py` compares frame by frame. The truth is: known meteors with a radiant miss below 3°, plus the new candidates confirmed on the review page. "This method" accepts a frame if it passes the radiant rule and has a score ≥ 0.5. MetDetPy counts as a hit if one of its boxes of class meteor contains the midpoint of the streak (margin 50 px).

| | precision | recall |
|---|---|---|
| this method (Geminids) | 0.92 | 0.99 |
| MetDetPy | 0.68 | 0.90 |
| found by both | 120 of 120 correct | — |

MetDetPy found 3 thin meteors that were missed here (1 px wide lines removed by a morphological opening). A fourth meteor found only by MetDetPy pointed 28° away from the radiant; it is a sporadic meteor and is not counted.

![meteors found only by MetDetPy](images/06_metdetpy_extra.jpg)

**What it does not solve.** The comparison is not an independent test of this method. The truth contains the outcome of this method's own review page, and for the already labelled meteors the kNN score is computed with the meteor itself in the reference set (distance 0), so for them the test reduces to the radiant rule. The figures therefore favour this method. The sizes of the four groups of frames in the comparison are not recorded on this page. The duplicate rules work in picture coordinates with limits in pixels chosen for this picture; they were not tested on other data. The 45 meteors of the existing layer were not checked for duplicates among themselves.

## 2. Cutting a meteor out of its frame

`pipeline/meteor_layer.py extract`. This is the step that decides how clean the layer can ever be.

**What goes wrong without it.** A meteor frame contains the meteor plus stars, sky glow, vignetting and the ground. A high-pass filter or a mask on the frame itself leaves a star lying on the trail, or the Milky Way behind it, in the meteor layer; it is then added to the sky a second time.

| Way of isolating the meteor | What it leaves in the layer | Used |
|---|---|---|
| high-pass or mask on the frame itself | stars on the trail, Milky Way behind it | no |
| frame − dilated maximum of shifted neighbours (`meteor_composite.py`, first composite) | clean of stars, but the dilated maximum over-subtracts around every star and the shift is a translation only | for detection and the first composite only |
| frame − median of star-registered neighbours (`meteor_layer.py extract`) | meteor plus single-frame noise | **yes** |

The three were compared by eye; the residual star flux of each was not measured.

**How it is done.** Subtract the neighbours, not a blurred copy of the frame itself.

1. Develop the meteor frame $$F$$ with the same float pipeline as the sky (hot pixels, flat, demosaic, colour matrix).
2. Take its neighbours: up to four frames, tried in the order ±1, ±2, ±3, with the same exposure time, taken within 300 s, and not themselves meteor frames. **Register each onto the meteor frame** by the star rotation of the [alignment step](pipeline.md#7-alignment-one-rotation-per-frame): the relative rotation $$\mathsf{R}_{\text{rel},j}$$ from matched stars gives a pixel map $$W_j$$ through the lens model, and the neighbour is resampled as $$\tilde N_j(\mathbf{x}) = N_j(W_j(\mathbf{x}))$$ with a Lanczos-4 kernel.
3. Subtract the median of the registered neighbours, pixel by pixel and channel by channel, and keep the positive part inside a soft mask $$\alpha$$:

   $$M(\mathbf{x}) = \alpha(\mathbf{x})\,\max\!\big(0,\ F(\mathbf{x}) - \operatorname{median}_j \tilde N_j(\mathbf{x})\big) .$$

   Stars, sky glow, vignetting and the ground cancel, because they are the same in the neighbours. What stays is the meteor plus the noise of one frame. With only one or two registered neighbours the mean replaces the median.
4. The mask $$\alpha$$ keeps only the meteor. A band 60 px wide is drawn around each detected streak, extended at both ends by 15 % of its length plus 20 px. Inside the band, the luminance of the difference is smoothed with $$\sigma_s$$ = 2 px and compared with the noise of the smoothed image, $$\sigma_\text{sm} = \sigma / (2\sqrt{\pi}\,\sigma_s)$$, where $$\sigma$$ is the robust noise of the difference. Pixels above 2.5 $$\sigma_\text{sm}$$ form connected components; components of at least 150 px are kept, dilated with a 9×9 ellipse and feathered with a Gaussian of σ = 2 px.
5. Resample $$M$$ onto the canvas of the sky stack with Lanczos-4, using the frame's own rotation: the meteor lands where it was **relative to the stars**. Negative values from the ringing of the kernel are set to 0.

Each meteor is saved as a small piece with its bounding box (`pieces/<name>.npy` and `.json`), so meteors can be dropped or re-weighted later without recomputing anything.

**First cleaning** (`clean_piece`). The streak is a straight line. The piece is rotated so that the streak is horizontal and smoothed **only along the streak** with a Gaussian of σ = 5 px, which averages the single-frame noise and keeps the cross-section sharp. The width of the core is measured from the full width at half maximum of the cross-section, $$\sigma_c = \operatorname{clip}(\mathrm{FWHM}/2.355,\ 0.7,\ 4.0)$$ px. The piece is cut to a band of half-width $$2.5\,\sigma_c + 0.5$$ px with a linear edge of 1.5 px. The ends are cut where the smoothed signal on the line falls below 3 times the noise measured beside the band. The piece is then rotated back.

**Settings used.**

| Parameter | Value | Where set |
|---|---|---|
| Neighbours | up to 4 of ±1, ±2, ±3; same exposure; within 300 s; no meteor frames | `cmd_extract` |
| Background | median (≥ 3 neighbours), mean (1–2) | `_extract_one` |
| Band around the streak | 60 px wide; ends extended by 0.15 × length + 20 px | `_extract_one` |
| Signal mask | smoothing σ = 2 px; threshold 2.5 $$\sigma_\text{sm}$$; components ≥ 150 px; dilation 9×9; feather σ = 2 px | `_extract_one` |
| Resampling | Lanczos-4 | `remap3` |
| `clean_piece` | along-track σ = 5 px; band 2.5 $$\sigma_c$$; edge 1.5 px; $$\sigma_c$$ clipped to 0.7–4.0 px; ends at 3 × noise | `clean_piece` defaults |

**How it was checked.** The check named for this step is visual: each meteor on a 200 % crop over the sky, with no star residue on the trail and no dark or bright band beside it. A numerical residual (for example the remaining star flux inside the band) was not measured.

**What it does not solve.** The noise of the piece is that of one frame plus that of the median of at most four frames. The positive clipping after the subtraction makes the remaining noise inside the mask positive on average; this bias was not measured. A star that changes between frames (scintillation), or a registration error, leaves a residue, which the 150 px component limit and the later cleaning remove only if it is separate from the trail.

## 3. Two cameras, one picture

**What has to be reconciled.** The Nikon and the Sony recorded the same sky with different clocks, lenses, sensitivities and colour filters. Meteors of both must appear once, at the right place and on one brightness scale.

**How it is done.**

- **Clocks.** The two camera clocks differ by 3508 s (Nikon time minus Sony time); the value was found by matching meteors seen by both cameras.
- **De-duplication between the cameras.** A meteor recorded by both cameras is kept once. Two rules are in the code, for two stages:
  - newly confirmed meteors (`research/meteor_review/new_meteors.py`): with the times $$t_a, t_b$$ on a common clock and the great-circle normals $$\mathbf{n}_a, \mathbf{n}_b$$, two meteors are the same if

    $$\lvert t_a - t_b \rvert < 40\ \text{s} \quad\text{and}\quad \arccos \lvert \mathbf{n}_a\cdot\mathbf{n}_b \rvert < 3^\circ ;$$

    Nikon frames are processed first, so the Nikon frame is the one kept;
  - merging the Sony pieces into the Nikon layer (`pipeline/sony_meteor_merge.py`): a Sony meteor is the same as a Nikon meteor if their times differ by less than 30 s plus the Sony exposure time and their centres on the canvas are less than 300 px apart; the Nikon one is kept.
- **Brightness and colour.** Sony frames are scaled to the Nikon by the flux of the same stars, per ISO/exposure setting, and corrected for the Sony's vignetting. The pairs of meteors seen by both cameras give a final correction per channel, the median (in the logarithm) of the Nikon/Sony flux ratio of the pairs. The star calibration is right for starlight; meteor light is line emission and falls differently into the two cameras' colour filters, so it needs different factors: G ×1.94, R ×1.42, B ×0.96.
- **True position.** Only meteors that were inside the frame. A second version rotates meteors from outside the frame about the radiant axis into the picture (`relocate.py`, `new_meteors.py`): the rotation angle is the smallest one, in steps of 1°, for which both ends lie at least 150 px inside the frame, the track is above the ground mask, and the midpoint is at least 300 px (350 px in `relocate.py`) from the meteors already placed. A rotation about the radiant keeps the distance from the radiant and the direction towards it. The final pictures use true positions.

**Settings used.**

| Parameter | Value | Where set |
|---|---|---|
| Clock difference | 3508 s | `--clock-offset 3508`; `knn.py`, `new_meteors.py` |
| Same meteor, new ones | < 40 s and < 3° | `new_meteors.py` |
| Same meteor, merge | < 30 s + exposure and < 300 px | `sony_meteor_merge.py` (`--dup-seconds`, `--dup-px`) |
| Meteor colour correction | G ×1.94, R ×1.42, B ×0.96 | result of `--pair-calibrate` |
| Moved version: margin, spacing, step | 150 px, 300 or 350 px, 1° | `new_meteors.py`, `relocate.py` |

The three duplicate rules side by side:

| Rule | Where | Time | Geometry | Kept |
|---|---|---|---|---|
| new meteors, before extraction | `new_meteors.py` | < 40 s | great-circle normals < 3° | Nikon |
| Sony pieces into the Nikon layer | `sony_meteor_merge.py` | < 30 s + exposure | centres < 300 px on the canvas | Nikon |
| extra meteors for the Nikon picture | `nikon_extra_meteors_3_dedup.py` | not used (25 s only for the wider limits) | direction ≤ 4°, < 70 px across, overlap > 30 % | the existing one, then the brighter |

How many pairs each rule found was not recorded.

The two cameras side by side, as far as the meteor layer is concerned:

| | Nikon D600 | Sony A7C II |
|---|---|---|
| Lens | 35 mm | 16 mm (groups 16 / 16.7 / 16.8 mm) |
| Pixel pitch (`--pixel-um`) | 5.967 µm | 5.12 µm |
| Frame names | `NKO_…` | `WZP…` |
| Clock | Sony + 3508 s | reference |
| Lens model | passes the sidereal-rate check | weak; refined on the Nikon stars |
| Scan for candidates | all frames with ≥ 2 usable neighbours | frames `WZP09358`–`WZP09982` with 15 s exposure |
| Brightness scale | reference | star flux per ISO/exposure setting, vignetting, then meteor pairs: G ×1.94, R ×1.42, B ×0.96 |
| Meteors at true position, Sony view at 23:02 | 87 | 55 |
| Meteors in the version with moved meteors | 90 | 72 |
| Meteors in the final Sony picture (115) | the 60 with the brightest peak | all Sony pieces that pass the sky test |
| Meteors in the final Nikon picture (77) | 45 in the existing layer and 32 added, each group from both cameras | split by camera printed by the script, not recorded |

**What came out.** On the Sony view at the reference time 23:02, the project notes record 142 meteors at their true position (Sony 55, Nikon 87) and 162 in the version with moved meteors (Sony 72, Nikon 90).

**What it does not solve.** The number of meteor pairs behind the colour correction and the scatter of their ratios are not recorded on this page. The uncertainty of the clock difference was not measured. The lens model of the 16 mm lens is weak (see the [sky pipeline](pipeline.md)); the position error of a Sony meteor on the Nikon canvas was not measured.

## 4. Brightness: why the first version looked flat

`landscape/sony_meteor_brightness_variants.py`, `landscape/nikon_meteors_curve.py`.

**What went wrong first.** Measured on the 115 meteors of the Sony picture: their true peak brightness spans about **30×**. Put through the same `asinh` stretch as the sky, that shrinks to less than **2×** (0.56–1.39 of white), and the brightest quarter clips. Every meteor looks equally bright, which is what the first version looked like.

**How it is done.** The decisive change is to stop applying a curve to **pixels** and apply it to **meteors**. Each meteor $$i$$ is scaled as a whole, so its own profile along the trail (bright in the middle, tapering at both ends) stays as recorded.

Let $$L_i$$ be the luminance of the piece and $$p_i$$ its peak, taken as the 99.9th percentile of $$G_{1.5} * L_i$$. Let $$\lambda_i = \ln p_i$$, and $$\lambda_{5}$$, $$\lambda_{97}$$ the 5th and 97th percentile of $$\lambda$$ over all meteors of the picture. The position of the meteor in that range is

$$t_i = \operatorname{clip}\!\left(\frac{\lambda_i - \lambda_{5}}{\lambda_{97} - \lambda_{5}},\ 0,\ 1.15\right),$$

and its peak is placed at the target

$$T_i = T_\text{lo} + (1.25 - T_\text{lo})\; t_i^{\,\gamma} .$$

With the final values $$T_\text{lo} = 0.08$$ and $$\gamma = 1.5$$ this is

$$T = 0.08 + 1.17\, t^{1.5} ,$$

in units where 1 is white. The meteor enters the layer as $$T_i \cdot \operatorname{tidy}(L_i / p_i)$$, where tidy is the cleaning of section 5.

So the order is kept, the faintest meteors sit at 8 % of white, and a meteor in the middle of the logarithmic range ($$t = 0.5$$) at 0.49. Meteors with $$t > 0.85$$ have $$T > 1$$ and clip slightly when the layer is written, which makes them look thicker, as bright meteors do; at the cap $$t = 1.15$$, $$T = 1.52$$.

**Settings used.**

| Parameter | Value | Where set |
|---|---|---|
| Peak $$p_i$$ | 99.9th percentile of the luminance smoothed with σ = 1.5 px | both scripts |
| Percentiles of the range | 5th and 97th of $$\ln p$$ | both scripts (`a5`, `a97`) |
| Cap of $$t$$ | 1.15 | both scripts |
| Upper anchor | 1.25 (value of $$T$$ at $$t = 1$$) | both scripts (`T_HI`) |
| $$T_\text{lo}$$ | 0.08 (environment variable `TLO`; default 0.30 in the Sony script, 0.08 in the Nikon script) | run as `TLO=0.08` |
| $$\gamma$$ | 1.5 (`TPOW`; default 0.8 in the Sony script, 1.5 in the Nikon script) | run as `TPOW=1.5` |

**What came out.** The versions that were built and compared by eye:

| Version | What it does | Verdict |
|---|---|---|
| same stretch as the sky | `asinh` on the layer | flat, all meteors alike |
| A, linear | true ratios, 90th percentile of the peaks = white | honest, but most meteors are invisible |
| B, C | gamma 0.6 / 0.4 on the layer | better, but the gamma also lifts the noise and fringe around each trail |
| D | **per-meteor** scaling, curve on the peak ($$T_\text{lo}$$ = 0.30, $$\gamma$$ = 0.8) | faint ones still too bright |
| **E3 (final)** | same, steeper curve ($$T_\text{lo}$$ = 0.08, $$\gamma$$ = 1.5), cleaned trails | chosen |

![left: same stretch as the sky; right: designed curve](images/18_meteor_curve.jpg)

**What it does not solve.** The curve is a design for the look, not photometry: the brightness ratios between meteors in the final layer are not the recorded ones (the recorded span of about 30× is compressed; the curve maps the 5th to 97th percentile range onto 0.08–1.25, a ratio of about 16). The choice between the versions was made by eye; no numerical criterion was used. The percentiles depend on the set of meteors, so adding or removing meteors changes the brightness of all others.

## 5. Making each trail clean

`landscape/meteor_tidy.py` (function `tidy`; the same code is inline in `landscape/sony_meteor_brightness_variants.py`).

**What went wrong first.** With the faint meteors pushed down, what remained ugly was the trails themselves: fat, fuzzy, with coloured fringes.

**How it is done.** Per meteor, on its luminance $$L$$ normalised to a peak of about 1, with $$L_b = G_1 * L$$:

1. **Axis.** Take the pixels with $$L_b > 0.12 \max L_b$$ (at least 30 are required). Their $$L_b$$-weighted centroid $$\mathbf{c}$$ and covariance matrix give the eigenvalues $$\lambda_\text{min} \le \lambda_\text{max}$$; the eigenvector of $$\lambda_\text{max}$$ is the trail axis.
2. **Reject pieces that are not trails.** With the length $$\ell$$ (1st to 99th percentile of the positions along the axis) and the width $$w = 2.355\sqrt{\lambda_\text{min}}$$, a piece is rejected if $$\ell < 45$$ px or $$\ell < 6\,w$$ (fragments, residue of a star).
3. **Thin core.** With $$d$$ the distance of a pixel from the axis, only a flat-topped profile along the axis is kept:

   $$K(d) = \exp\!\left[-\left(\frac{d}{1.8\,\sigma}\right)^{4}\right], \qquad \sigma = \operatorname{clip}\!\big(1.6\sqrt{\lambda_\text{min}},\ 1.6,\ 3.2\big)\ \text{px} .$$

   The profile is nearly flat over the core and falls to 2 % at $$d = 2.5\,\sigma$$. The clip of $$\sigma$$ matters for meteors projected from the other camera, which are blurred by the resampling and would otherwise be fat.
4. **Soft threshold.** Nothing below 5 % of the meteor's own peak, full weight from 15 %, with a smooth step in between:

   $$u = \operatorname{clip}\!\left(\frac{L_b - 0.05}{0.10},\ 0,\ 1\right), \qquad S = u^2\,(3 - 2u) .$$

   This removes the fuzz at the ends.
5. **Colour.** The colour is taken from the colour source blurred with a Gaussian of σ = 3 px, normalised to a mean of 1 over the channels, $$\mathbf{C}$$, and reduced to 80 % saturation, $$\mathbf{C}' = 1 + 0.8\,(\mathbf{C} - 1)$$. No pixel-scale colour fringes remain.

The cleaned meteor is

$$\operatorname{tidy}(L) = \max(0,\ L\,K\,S)\;\mathbf{C}' .$$

**Settings used.**

| Parameter | Value | Where set |
|---|---|---|
| Mask for the axis fit | $$L_b$$ > 12 % of its maximum, ≥ 30 px | `tidy` |
| Minimum length | 45 px (`min_len`) | `tidy` |
| Minimum length-to-width ratio | 6 | `tidy` |
| Core profile | $$\exp(-(d/1.8\sigma)^4)$$ | `tidy` |
| Core $$\sigma$$ | $$1.6\sqrt{\lambda_\text{min}}$$, clipped to 1.6–3.2 px | `tidy` |
| Soft threshold | 5 % to 15 % of the peak, smooth step | `tidy` |
| Colour blur, saturation | σ = 3 px, 0.8 | `tidy` |

**What came out.** The number of pieces rejected in step 2 is printed by the scripts; it is not recorded on this page. Trail widths before and after the cleaning were not measured.

**The thing that looked like bad cut-outs but was not.** After all this the meteors still looked coarse in the composite. The cause was not in the meteor layer at all: the **sky** underneath had a slightly darker band beside each trail. The sky without meteors had been built as the darker of "graded picture" and "plain sky through the same curve" inside the meteor zone, and the graded picture carries a darker fringe next to bright trails. The minimum kept it: a dark sleeve around every meteor, which reads as a thick, dirty outline. `landscape/split_sky_meteors.py` now uses the plain sky layer (through the grading curve) directly inside the meteor zone, $$\text{sky} = (1 - m)\,\text{graded} + m\,\text{plain}$$, where the zone $$m$$ is the meteor layer above a level of 0.004, dilated by 7×7 px and feathered with σ = 3 px. That removed the sleeve.

**What it does not solve.** The core profile assumes a straight trail; a meteor with a curved image (strong distortion near the frame edge) or a terminal burst wider than the core is narrowed. The Gaussian colour blur is isotropic, so the colour does not vary across the trail and varies along it only on scales above about 3 px. The depth of the dark band before the fix was not measured.

## 6. Glow

`glow_even` in `landscape/meteor_tidy.py`.

**What went wrong first.** A meteor without glow looks like a scratch; with a wrong glow it looks like a tube. The first recipe blurred the layer at two radii (3 and 9–10 px), with a gamma: $$0.6\,G_3 * Q + 0.4\,G_{10} * Q$$, then $$0.5\,\operatorname{clip}(1.3\,g, 0, 1)^{1/2.2}$$ in `sony_meteor_brightness_variants.py`. It gave a bright rim and then a plateau, a visible edge to the halo.

**How it is done.** The source of the glow is the cleaned and scaled trail $$\mathbf{b}_i = T_i \operatorname{tidy}(L_i/p_i)$$ raised to the power 2.2 and weighted once more by the meteor's target brightness, so only bright meteors glow noticeably:

$$Q = \sum_i T_i\,\operatorname{clip}(\mathbf{b}_i, 0, 1)^{2.2}$$

(in the Nikon script the pixel-wise maximum over the meteors replaces the sum). The source is blurred at four radii with falling weights and summed,

$$g = \sum_{k=1}^{4} w_k\,\big(G_{\sigma_k} * Q\big), \qquad (w_k) = (0.40,\ 0.30,\ 0.20,\ 0.10), \quad (\sigma_k) = (2,\ 5,\ 12,\ 28)\ \text{px} ,$$

and scaled afterwards:

$$\text{glow} = 0.42\;\operatorname{clip}(1.6\,g,\ 0,\ 1)^{1/1.5} .$$

The sum of several Gaussians falls off continuously, without a rim. The post-scaling lifts the faint outer part (exponent 1/1.5) and limits the glow to 0.42 of white.

The glow is its own layer (Linear Dodge), so its strength can be changed in Photoshop with the opacity slider.

**Settings used.**

| Parameter | Value | Where set |
|---|---|---|
| Source exponent, weight | 2.2, $$T_i$$ | `sony_meteor_brightness_variants.py`, `nikon_meteors_curve.py` |
| Weights $$w_k$$ | 0.40, 0.30, 0.20, 0.10 | `glow_even` |
| Radii $$\sigma_k$$ | 2, 5, 12, 28 px | `glow_even` |
| Post-scaling | gain 1.6, exponent 1/1.5, level 0.42 | `glow_even` |
| First recipe | σ = 3 and 10 px, weights 0.6 / 0.4, gain 1.3, exponent 1/2.2, level 0.5 | `sony_meteor_brightness_variants.py` (without `GLOW=even`) |

The recipes side by side:

| | First recipe, Sony | First recipe, Nikon (`add_meteor_glow.py`) | Final (`glow_even`) |
|---|---|---|---|
| Radii σ | 3, 10 px | 3, 9 px | 2, 5, 12, 28 px |
| Weights | 0.6, 0.4 | 0.7, 0.3 | 0.40, 0.30, 0.20, 0.10 |
| Gain before the exponent | 1.3 | 1.3 | 1.6 |
| Exponent | 1/2.2 | 1/2.2 | 1/1.5 |
| Level | 0.5 | 0.45 | 0.42 |
| Seen at 100 % | bright rim, then a plateau | same | continuous fall-off |

**What came out.** The recipes were compared by eye; the rim of the first recipe is not present in the final one. The radial profile of the glow was not measured.

**What it does not solve.** The glow is a design element. It does not model the scattering in the lens or in the atmosphere, and its radii are in pixels of the final picture, not in angle.

## 7. The Nikon picture

`landscape/nikon_meteors_curve.py`.

**What is different here.** The Nikon picture uses the same curve, the same cleaning and the same glow, but 45 of its 77 meteors exist only as a finished layer (already stretched and merged), not as single pieces.

**How it is done.**

- **The 45 of the existing layer** are separated by their recorded trail lines (from `nikon_extra_meteors_3_dedup.py`). Around each line a band is cut from the linear layer: full weight up to 18 px from the line, falling linearly to 0 at 24 px; along the line the band reaches 20 px beyond each recorded end at full weight and falls to 0 at 30 px. Light of the existing layer that lies on no recorded line is collected as separate components (at least 400 px in area); a component that fails the trail test of section 5 is dropped as a fragment.
- **The 32 added later** come from their raw pieces, resampled into the Nikon view.
- **One brightness unit.** The 45 exist in the units of the linear layer file, the 32 in the units of the pieces. One factor brings the file to piece units: the median ratio, on the green channel, between the existing layer mapped back through the measured curve and the linear file; the script prints the factor and its relative interquartile range.
- **Curve, cleaning, glow** as in sections 4–6, with $$T_\text{lo}$$ = 0.08 and $$\gamma$$ = 1.5 as defaults; the percentiles $$\lambda_5, \lambda_{97}$$ are taken over the 77 meteors. Overlapping meteors are combined by the pixel-wise maximum.
- A reviewed meteor too short for the axis fit is kept with the threshold only (step 4 of section 5, without the core profile).
- **Colour of the added meteors.** Their linear values are passed through the measured curve "linear → existing layer", multiplied by the equivalent gain of the adjustment layers above the meteor layer in the original file (R 1.43, G 1.46, B 1.80), and mixed 75 % towards the mean colour of the existing meteors, because faint meteors converted directly come out green.

**Settings used.**

| Parameter | Value | Where set |
|---|---|---|
| Band around a recorded line | 18 px full, 0 at 24 px; ends +20 px full, 0 at +30 px | `nikon_meteors_curve.py` |
| Left-over components | area ≥ 400 px, after a 15×15 px dilation | same |
| $$T_\text{lo}$$, $$\gamma$$, colour mix | 0.08, 1.5, 0.75 (`TLO`, `TPOW`, `COLMIX`) | same |
| Gains of the added meteors | R 1.43, G 1.46, B 1.80 | same (`gain`) |

The two final pictures side by side:

| | Sony picture | Nikon picture |
|---|---|---|
| Script | `sony_meteor_brightness_variants.py` | `nikon_meteors_curve.py` |
| Meteors | 115 (a 75-meteor version is also written) | 77 (45 + 32) |
| Source of the pieces | raw pieces of both cameras, after `clean_piece` | 45 cut from a finished layer, 32 raw pieces |
| $$T_\text{lo}$$, $$\gamma$$ | 0.08, 1.5 (set by `TLO`, `TPOW`; defaults 0.30, 0.8) | 0.08, 1.5 (defaults) |
| Percentile range of the peaks | over the 115 | over the 77 |
| Overlapping meteors | summed | pixel-wise maximum |
| Piece that fails the trail test | dropped | dropped if a left-over fragment, kept with the threshold only if a reviewed meteor |
| Glow | `GLOW=even`, same four Gaussians | `glow_even` |
| Peak span before the curve | about 30× | printed by the script, not recorded |

**What came out.** 77 meteors: 45 from the existing layer and 32 added. One meteor is kept with the threshold only. The unit factor, its interquartile range and the peak ratio between the 97th and 5th percentile are printed by the script; they are not recorded on this page.

**What it does not solve.** A band around a line cannot separate two meteors of the existing layer that cross or lie closer than the band width. The existing 45 were stretched before they were separated, so their recovered linear brightness depends on the measured curve. If the existing layer contains a duplicate, this procedure does not remove it.

## Sources

- Cover, T. M., & Hart, P. E. (1967). Nearest neighbor pattern classification. *IEEE Transactions on Information Theory*, 13(1), 21–27.
- Duda, R. O., & Hart, P. E. (1972). Use of the Hough transformation to detect lines and curves in pictures. *Communications of the ACM*, 15(1), 11–15.
- Dudani, S. A. (1976). The distance-weighted k-nearest-neighbor rule. *IEEE Transactions on Systems, Man, and Cybernetics*, SMC-6(4), 325–327.
- Matas, J., Galambos, C., & Kittler, J. (2000). Robust detection of lines using the progressive probabilistic Hough transform. *Computer Vision and Image Understanding*, 78(1), 119–137.

Next: [Landscape and compositing](landscape.md) · [The layered output](layers.md)
