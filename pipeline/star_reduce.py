#!/usr/bin/env python3
"""
Star reduction on a stretched (LOOK) sky, so nebulae and the Milky Way come forward.

  background = two 5x5 median passes (removes stars, keeps nebulae and the background level)
  stars      = image - background (>= 0)
  smaller    = grey erosion of the star part (each star loses ~`shrink` px of radius) x `dim`
  result     = image - mask * (stars - smaller); the mask is the stars only, nebulae and background stay.

Usage:
  python star_reduce.py --img SKY_LOOK_f32.tif --out OUT_f32.tif [--shrink 1] [--dim 0.8] [--strength 1]
"""
import argparse

import cv2
import numpy as np
import tifffile


def disc(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def reduce_stars(img, shrink=1, dim=0.8, k=3.0, strength=1.0):
    """Stars = image - local median background (two 5x5 median passes: removes stars, keeps nebulae and
    the true background level, so no dark holes). Inside a soft star mask the star part is replaced by its
    grey erosion (radius `shrink` px) times `dim`."""
    a = np.nan_to_num(img).astype(np.float32)
    bg = np.dstack([cv2.medianBlur(cv2.medianBlur(np.ascontiguousarray(a[..., c]), 5), 5) for c in range(3)])
    S = np.clip(a - bg, 0, None)
    L = S.mean(2)
    n = 1.4826 * float(np.median(np.abs(L - np.median(L))))
    m = np.clip((cv2.GaussianBlur(L, (0, 0), 1.0) - k * n) / (2 * n), 0, 1)
    m = cv2.GaussianBlur(cv2.dilate(m, disc(1)), (0, 0), 1.0)[..., None]
    small = np.dstack([cv2.erode(S[..., c], disc(shrink)) for c in range(3)]) if shrink else S
    out = a - strength * m * (S - dim * small)
    out[np.isnan(img)] = np.nan
    return out.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--shrink", type=int, default=1); ap.add_argument("--dim", type=float, default=0.8)
    ap.add_argument("--strength", type=float, default=1.0, help="0..1, how much of the reduction is applied")
    a = ap.parse_args()
    out = reduce_stars(tifffile.imread(a.img).astype(np.float32), a.shrink, a.dim, strength=a.strength)
    tifffile.imwrite(a.out, out, photometric="rgb")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
