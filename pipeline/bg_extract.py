#!/usr/bin/env python3
"""
Background (gradient) extraction for a linear float32 sky stack, like Siril's "Background Extraction":
light pollution, airglow and the brighter sky toward the horizon are modelled as a smooth surface per
channel and subtracted, then the sky is set to one neutral level. Stars, the Milky Way and nebulae are
kept out of the fit: samples are medians of boxes on a star-removed, binned image, and boxes brighter than
the fitted surface (iteratively, sigma clipped) are rejected. Low polynomial degrees cannot follow
nebulae (Barnard's loop, Milky Way), higher degrees remove more of the gradient but risk eating them.

Usage:
  python bg_extract.py --img SKY_linear_f32.tif --degree 2 3 4 [--grid 32]
  -> SKY_bgfree_d<deg>_linear_f32.tif, _bgmodel_d<deg>.jpg, _bgfree_d<deg>_preview.jpg, _samples_d<deg>.jpg
"""
import argparse, os

import cv2
import numpy as np
import tifffile


def poly_terms(x, y, deg):
    return np.stack([x ** i * y ** j for i in range(deg + 1) for j in range(deg + 1 - i)], -1)


def fit_background(img, deg, grid=32, k=2.0, bin_=8):
    H, W, _ = img.shape
    valid = ~np.isnan(img[..., 1])
    a = np.where(valid[..., None], img, 0).astype(np.float32)
    # star-removed binned image (median of bins via resize + median filter)
    hb, wb = H // bin_, W // bin_
    small = cv2.resize(a, (wb, hb), interpolation=cv2.INTER_AREA)
    vs = cv2.resize(valid.astype(np.float32), (wb, hb), interpolation=cv2.INTER_AREA) > 0.999
    small = np.dstack([cv2.medianBlur(small[..., c], 5) for c in range(3)])
    # boxes
    ny = max(4, int(round(grid * H / W))); nx = grid
    ys = np.linspace(0, hb, ny + 1).astype(int); xs = np.linspace(0, wb, nx + 1).astype(int)
    P, V = [], []
    for i in range(ny):
        for j in range(nx):
            box = small[ys[i]:ys[i + 1], xs[j]:xs[j + 1]]; vb = vs[ys[i]:ys[i + 1], xs[j]:xs[j + 1]]
            if vb.mean() < 0.9:
                continue
            P.append(((xs[j] + xs[j + 1]) / 2 / wb, (ys[i] + ys[i + 1]) / 2 / hb))
            V.append(np.median(box[vb], axis=0))
    P = np.array(P); V = np.array(V)
    A = poly_terms(P[:, 0] * 2 - 1, P[:, 1] * 2 - 1, deg)
    keep = np.ones(len(P), bool)
    Lv = V.mean(1)
    for _ in range(10):                                    # reject boxes above the surface (MW, nebulae)
        coef, *_ = np.linalg.lstsq(A[keep], Lv[keep], rcond=None)
        r = Lv - A @ coef
        s = 1.4826 * np.median(np.abs(r[keep] - np.median(r[keep]))) + 1e-12
        new = (r < k * s) & (r > -4 * s)
        if (new == keep).all():
            break
        keep = new
    coefs = [np.linalg.lstsq(A[keep], V[keep, c], rcond=None)[0] for c in range(3)]
    # model at full resolution (evaluate on a coarse grid, upsample: it is smooth)
    gy, gx = np.mgrid[0:hb, 0:wb]
    T = poly_terms((gx + 0.5) / wb * 2 - 1, (gy + 0.5) / hb * 2 - 1, deg)
    model = np.dstack([cv2.resize((T @ c).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC) for c in coefs])
    return model, P, keep


def stretch(img, lo=None, span=None):
    v = img[~np.isnan(img[..., 1])]
    if lo is None:
        lo = np.nanpercentile(v, 5, axis=0)
    if span is None:
        span = float(np.max(np.nanpercentile(v, 99.8, axis=0) - lo))
    d = np.arcsinh(np.clip((img - lo) / span, 0, None) * 30) / np.arcsinh(30)
    return (np.nan_to_num(np.clip(d, 0, 1)) * 255).astype(np.uint8)[..., ::-1]


def small(im, w=2000):
    return cv2.resize(im, (w, int(im.shape[0] * w / im.shape[1])), interpolation=cv2.INTER_AREA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img", required=True); ap.add_argument("--degree", nargs="+", type=int, default=[2, 3])
    ap.add_argument("--grid", type=int, default=32); ap.add_argument("--k", type=float, default=2.0)
    a = ap.parse_args()
    img = tifffile.imread(a.img).astype(np.float32)
    base = a.img.replace("_linear_f32.tif", "")
    for deg in a.degree:
        model, P, keep = fit_background(img, deg, a.grid, a.k)
        level = float(np.nanmedian(model[..., 1]))            # one neutral sky level for all channels
        out = img - model + level
        tifffile.imwrite(f"{base}_bgfree_d{deg}_linear_f32.tif", out.astype(np.float32), photometric="rgb")
        cv2.imwrite(f"{base}_bgfree_d{deg}_preview.jpg", small(stretch(out)), [cv2.IMWRITE_JPEG_QUALITY, 90])
        m = model - np.nanmin(model.reshape(-1, 3), 0)
        mi = (np.clip(m / np.nanmax(m), 0, 1) * 255).astype(np.uint8)[..., ::-1]
        cv2.imwrite(f"{base}_bgmodel_d{deg}.jpg", small(mi, 800), [cv2.IMWRITE_JPEG_QUALITY, 85])
        sp = small(stretch(img)).copy(); h, w = sp.shape[:2]
        for (x, y), kk in zip(P, keep):
            cv2.circle(sp, (int(x * w), int(y * h)), 6, (0, 255, 0) if kk else (0, 0, 255), 1)
        cv2.imwrite(f"{base}_samples_d{deg}.jpg", sp, [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(f"degree {deg}: {keep.sum()}/{len(keep)} background boxes used")


if __name__ == "__main__":
    main()
