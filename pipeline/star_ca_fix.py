#!/usr/bin/env python3
"""
Remove the blue halos around stars in a linear sky stack and re-balance the star colour.

Why stars look blue (measured on the Nikon View 1 stack, ~14 000 stars):
  1. Lens chromatic aberration: blue is focused less sharply than green (star PSF sigma R 1.12, G 0.97,
     B 1.56 px). A star's core is yellow (B/G ~0.6) and a ring at r = 2..3 px is blue (B/G ~2). Once
     stretched the core clips to white and the blue ring is what the eye sees.
  2. Too small a photometry aperture in star_color.py (7x7 px): it misses blue's wide wing, and green's
     slight dark ring (Lanczos / demosaic undershoot) lands in its background annulus. Measured with a
     large aperture the median star was still B/G 1.21, R/G 1.13.

Baseline (default, in this order):
  1. rl_refocus: Richardson-Lucy re-focus of R and B to green's PSF (10 iterations).
  2. star_colour_fix:
  - background + nebulae = a smooth model (8x binned, median 5, upsampled); star signal S = image - model.
  - inside star footprints (soft mask from smoothed luminance above the noise), every channel gets the
    star's luminance profile times the star's own colour, the colour measured over a few pixels
    (Gaussian sigma) with saturated cores down-weighted: C' = bg_C + S_L * blur(w S_C) / blur(w S_L).
    Luminance and star size stay as they are, the colour no longer changes from core to ring.
  - outside stars nothing changes (background, nebulae, noise).
    Bright (saturated) stars and nebulae are left to step 1 only.
  3. recalibrate: sets the median star white with a large aperture (r < 7 px); the background keeps its
    neutral level.

Usage:
  python star_ca_fix.py --img SKY_linear_f32.tif [..] [--rl 10] [--no-starfix] [--no-recal] [--gains-out J]
  -> SKY_starfix_linear_f32.tif
"""
import argparse

import cv2
import numpy as np
import tifffile


def smooth_background(a, bin_=8):
    h, w, _ = a.shape
    sm = cv2.resize(a, (w // bin_, h // bin_), interpolation=cv2.INTER_AREA)
    sm = np.dstack([cv2.medianBlur(np.ascontiguousarray(sm[..., c]), 5) for c in range(3)])
    return cv2.resize(sm, (w, h), interpolation=cv2.INTER_CUBIC)


def star_colour_fix(img, sigma=4.0, k=1.0, sat_t=0.25, bright=400.0, neb_n=3.0):
    a = np.nan_to_num(img).astype(np.float32)
    bg = smooth_background(a)
    S = a - bg
    L = S.mean(2)
    n = 1.4826 * float(np.median(np.abs(L - np.median(L))))
    # star footprint: smoothed luminance above k*noise, grown so the full (blue) wing is inside
    Lb = cv2.GaussianBlur(L, (0, 0), 2)
    m = np.clip((Lb - k * n) / (2 * n), 0, 1)
    m = cv2.dilate(m, np.ones((9, 9), np.uint8))
    m = cv2.GaussianBlur(m, (0, 0), 3)
    # leave bright (saturated) stars and nebulae alone: the per-pixel colour model breaks there
    big = cv2.dilate((Lb > bright * n).astype(np.uint8), np.ones((41, 41), np.uint8)).astype(np.float32)
    bgL = bg.mean(2); neb = np.clip((bgL - np.median(bgL)) / (neb_n * n), 0, 1)
    m *= (1 - cv2.GaussianBlur(big, (0, 0), 6)) * (1 - cv2.GaussianBlur(neb, (0, 0), 6))
    # colour per pixel = star colour over ~sigma px; saturated / near-saturated cores weigh little
    w = 1.0 / (1.0 + (np.clip(L, 0, None) / sat_t) ** 2)
    num = [cv2.GaussianBlur(S[..., c] * w, (0, 0), sigma) for c in range(3)]
    den = cv2.GaussianBlur(L * w, (0, 0), sigma)
    # where the small kernel sees only saturated core, take the colour from a wider kernel
    num2 = [cv2.GaussianBlur(S[..., c] * w, (0, 0), 3 * sigma) for c in range(3)]
    den2 = cv2.GaussianBlur(L * w, (0, 0), 3 * sigma)
    ok = den > 0.3 * n
    ok2 = den2 > 0.1 * n
    out = a.copy()
    for c in range(3):
        r1 = num[c] / np.where(ok, den, 1)
        r2 = num2[c] / np.where(ok2, den2, 1)
        rc = np.where(ok, r1, np.where(ok2, r2, 1.0))
        rc = np.clip(rc, 0.2, 3.0)
        out[..., c] = m * (bg[..., c] + L * rc) + (1 - m) * a[..., c]
    out[np.isnan(img)] = np.nan
    return out.astype(np.float32)


def total_star_colour(img, ap_r=7.0, bg=(10.0, 14.0), pct=99.5):
    """Median star R/G and B/G with a large aperture that holds the whole star."""
    a = np.nan_to_num(img).astype(np.float32)
    L = a.mean(2); hp = L - cv2.GaussianBlur(L, (0, 0), 8)
    mx = cv2.dilate(hp, np.ones((11, 11), np.uint8))
    sat = cv2.dilate((a.max(2) > 0.9 * a.max()).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    ys, xs = np.nonzero((hp == mx) & (hp > np.percentile(hp, pct)) & ~sat)
    h = int(bg[1]) + 1
    ok = (ys >= h) & (xs >= h) & (ys < a.shape[0] - h) & (xs < a.shape[1] - h)
    yy, xx = np.mgrid[-h:h + 1, -h:h + 1]; r = np.hypot(yy, xx)
    S = np.stack([a[y - h:y + h + 1, x - h:x + h + 1] for y, x in zip(ys[ok], xs[ok])])
    b = np.median(S[:, (r >= bg[0]) & (r < bg[1])], 1)
    f = S[:, r < ap_r].sum(1) - b * (r < ap_r).sum()
    f = f[(f > 0).all(1)]
    return np.median(f[:, 0] / f[:, 1]), np.median(f[:, 2] / f[:, 1]), len(f)


def recalibrate(img):
    """Make the median star white in total flux; the sky background keeps its neutral level."""
    rg, bg_, n = total_star_colour(img)
    level = np.nanmedian(img.reshape(-1, 3)[::97], 0)
    g = np.array([1 / rg, 1.0, 1 / bg_], np.float32)
    print(f"  total star colour R/G {rg:.3f} B/G {bg_:.3f} ({n} stars) -> extra gains R {g[0]:.3f} B {g[2]:.3f}")
    return ((img - level) * g + level).astype(np.float32), g


def rl_refocus(img, psf=(1.12, 0.97, 1.56), it=10, ped=0.02):
    """Re-focus R and B to green's sharpness: Richardson-Lucy with the Gaussian that turns green's PSF
    into the channel's PSF (sigma_k = sqrt(sigma_c^2 - sigma_G^2)). RL keeps values positive, so there is
    no ringing around saturated stars, unlike a linear (Wiener) deconvolution."""
    out = np.nan_to_num(img).astype(np.float32).copy()
    for c in range(3):
        sk = np.sqrt(max(psf[c] ** 2 - psf[1] ** 2, 0.0))
        if sk < 0.2:
            continue
        y = np.clip(out[..., c], -0.5 * ped, None) + ped
        u = y.copy()
        for _ in range(it):
            u *= cv2.GaussianBlur(y / np.maximum(cv2.GaussianBlur(u, (0, 0), sk), 1e-6), (0, 0), sk)
        out[..., c] = u - ped
    out[np.isnan(img)] = np.nan
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img", nargs="+", required=True)
    ap.add_argument("--rl", type=int, default=10, help="Richardson-Lucy iterations for R/B re-focus (0 = off)")
    ap.add_argument("--psf", type=float, nargs=3, default=[1.12, 0.97, 1.56], help="star PSF sigma R G B (px)")
    ap.add_argument("--no-starfix", action="store_true", help="skip the per-star colour fix")
    ap.add_argument("--no-recal", action="store_true", help="skip the large-aperture colour re-balance")
    ap.add_argument("--sigma", type=float, default=4.0, help="star colour smoothing scale (px)")
    ap.add_argument("--gains-out", default=None, help="write the extra recal gains to this JSON")
    a = ap.parse_args()
    import json
    for p in a.img:
        img = tifffile.imread(p).astype(np.float32)
        out = rl_refocus(img, a.psf, a.rl) if a.rl else img
        if not a.no_starfix:
            out = star_colour_fix(out, a.sigma)
        g = np.ones(3, np.float32)
        if not a.no_recal:
            out, g = recalibrate(out)
        dst = p.replace("_linear_f32.tif", "_starfix_linear_f32.tif")
        tifffile.imwrite(dst, out.astype(np.float32), photometric="rgb")
        print("wrote", dst)
        if a.gains_out:
            json.dump(dict(extra_gains_rgb=g.tolist(), rl_iterations=a.rl, psf_sigma=a.psf,
                           note="apply to other linear layers (meteors, landscape) of this view after the "
                                "star_color.json gains"), open(a.gains_out, "w"), indent=1)


if __name__ == "__main__":
    main()
