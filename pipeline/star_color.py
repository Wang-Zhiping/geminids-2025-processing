#!/usr/bin/env python3
"""
Star-based colour calibration of a linear float32 sky stack (a light version of Siril's photometric colour
calibration, without a catalogue): aperture photometry of thousands of field stars, per-channel gains so
that the median star is white (R = G = B), background left untouched (it is neutralised only for previews).
The same gains are written to JSON so other layers of this view (meteors, landscape) can use them.

Usage:
  python star_color.py --sky SKY_linear_f32.tif [--apply OTHER.tif ...] [--preview]
"""
import argparse, json, os

import cv2
import numpy as np
import tifffile


def star_gains(img, max_stars=8000):
    a = np.nan_to_num(img).astype(np.float32)
    L = a.mean(2)
    hp = L - cv2.GaussianBlur(L, (0, 0), 8)
    mx = cv2.dilate(hp, np.ones((9, 9), np.uint8))
    sat = cv2.dilate((a.max(2) > 0.9 * np.nanmax(a)).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    ys, xs = np.nonzero((hp == mx) & (hp > np.percentile(hp, 99.5)) & ~sat)
    ok = (ys > 10) & (xs > 10) & (ys < a.shape[0] - 10) & (xs < a.shape[1] - 10)
    ys, xs = ys[ok], xs[ok]
    if len(ys) > max_stars:
        sel = np.random.default_rng(0).choice(len(ys), max_stars, replace=False); ys, xs = ys[sel], xs[sel]
    ring = np.ones((13, 13), np.float32); ring[3:10, 3:10] = 0
    f = []
    for y, x in zip(ys, xs):
        box = a[y - 6:y + 7, x - 6:x + 7]
        f.append(box[3:10, 3:10].sum((0, 1)) - (box * ring[..., None]).sum((0, 1)) / ring.sum() * 49)
    f = np.array(f); f = f[(f > 0).all(1)]
    rg, bg = np.median(f[:, 0] / f[:, 1]), np.median(f[:, 2] / f[:, 1])
    return np.array([1 / rg, 1.0, 1 / bg]), len(f)


def preview(img, path, width=2000):
    v = img[~np.isnan(img[..., 1])]
    lo = np.nanpercentile(v, 5, axis=0); span = float(np.max(np.nanpercentile(v, 99.8, axis=0) - lo))
    d = np.arcsinh(np.clip((img - lo) / span, 0, None) * 30) / np.arcsinh(30)
    im = (np.nan_to_num(np.clip(d, 0, 1)) * 255).astype(np.uint8)[..., ::-1]
    cv2.imwrite(path, cv2.resize(im, (width, int(im.shape[0] * width / im.shape[1])), interpolation=cv2.INTER_AREA),
                [cv2.IMWRITE_JPEG_QUALITY, 90])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sky", required=True); ap.add_argument("--apply", nargs="*", default=[])
    ap.add_argument("--preview", action="store_true")
    a = ap.parse_args()
    sky = tifffile.imread(a.sky)
    g, n = star_gains(sky)
    base = a.sky.replace("_sky_linear_f32.tif", "")
    json.dump(dict(gains_rgb=g.tolist(), stars=int(n), note="multiply linear R,G,B by these gains"),
              open(base + "_star_color.json", "w"), indent=1)
    print(f"{os.path.basename(base)}: {n} stars, gains R {g[0]:.3f} G 1 B {g[2]:.3f}")
    out = sky * g.astype(np.float32)
    tifffile.imwrite(base + "_sky_starcal_linear_f32.tif", out, photometric="rgb")
    if a.preview:
        preview(out, base + "_starcal_preview.jpg")
    for p in a.apply:
        x = tifffile.imread(p) * g.astype(np.float32)
        tifffile.imwrite(p.replace("_linear_f32.tif", "_starcal_linear_f32.tif"), x, photometric="rgb")


if __name__ == "__main__":
    main()
