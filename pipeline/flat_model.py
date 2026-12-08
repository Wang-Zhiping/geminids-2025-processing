#!/usr/bin/env python3
"""
Synthetic flat (vignetting) from the night frames themselves, per Bayer channel.

Each frame's CFA plane is divided by its own sky median; ground is masked out (per-segment sky masks);
the median over many frames at different pointings removes stars and averages sky gradients. A radial
model  log V = a r^2 + b r^4 + c r^6  (+ a plane a*x + b*y that absorbs the residual sky gradient and is
then discarded) is fitted, so the flat is smooth and holds no stars, noise or gradients.

Usage:
  python flat_model.py --work WORKDIR --dirs D1 D2 .. --masks MASKDIR --out flat_nikon.npy [--n 60]
"""
import argparse, glob, json, os, re

import cv2
import numpy as np

from landscape_stack import raw_info, read_cfa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True); ap.add_argument("--masks", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=60)
    a = ap.parse_args()
    import bottleneck as bn
    masks = []
    for p in glob.glob(os.path.join(a.masks, "skymask_*_*.png")):
        m = re.match(r"skymask_([A-Z]+_?\d+)_([A-Z]+_?\d+)\.png", os.path.basename(p))
        masks.append((m.group(1), m.group(2), cv2.imread(p, 0) > 0))
    files = sorted({f for d in a.dirs for f in glob.glob(os.path.join(d, "*")) if f.lower().endswith((".nef", ".arw"))})
    name = lambda p: os.path.splitext(os.path.basename(p))[0]
    files = [f for f in files if any(lo <= name(f) <= hi for lo, hi, _ in masks)]
    sel = [files[i] for i in np.linspace(0, len(files) - 1, min(a.n, len(files))).astype(int)]
    info = raw_info(sel[0]); H, W = info["H"], info["W"]
    planes = [[[] for _ in range(2)] for _ in range(2)]
    for p in sel:
        sky = next(m for lo, hi, m in masks if lo <= name(p) <= hi)
        sky = cv2.erode(sky.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        cfa = read_cfa(p, H, W, info["black"], info["colors"])
        for i in range(2):
            for j in range(2):
                q = cfa[i::2, j::2][: sky.shape[0], : sky.shape[1]].astype(np.float32)
                med = np.median(q[sky])
                planes[i][j].append(np.where(sky, q / med, np.nan).astype(np.float32))
    h2, w2 = planes[0][0][0].shape
    flat = np.zeros((H, W), np.float32); report = {}
    for i in range(2):
        for j in range(2):
            m = bn.nanmedian(np.stack(planes[i][j]), axis=0)
            m = cv2.blur(np.nan_to_num(m, nan=0), (15, 15)) / np.maximum(cv2.blur((~np.isnan(m)).astype(np.float32), (15, 15)), 1e-6)
            yy, xx = np.mgrid[0:h2, 0:w2]
            X = (2 * xx + j - (W - 1) / 2); Y = (2 * yy + i - (H - 1) / 2)
            rn = np.hypot(X, Y) / np.hypot(W / 2, H / 2)
            ok = np.isfinite(m) & (m > 0)
            ok[::1] &= (np.add.outer(np.arange(h2) % 4, np.arange(w2) % 4) == 0)
            A = np.stack([rn ** 2, rn ** 4, rn ** 6, X / W, Y / H, np.ones_like(rn)], -1)
            coef, *_ = np.linalg.lstsq(A[ok], np.log(m[ok]), rcond=None)
            logv = coef[0] * rn ** 2 + coef[1] * rn ** 4 + coef[2] * rn ** 6
            flat[i::2, j::2] = np.exp(logv).astype(np.float32)
            ch = "RGGB"[2 * i + j] + ("" if (i, j) not in ((1, 0),) else "2")
            report[ch] = dict(coef=[float(c) for c in coef[:3]], corner_falloff=float(np.exp(coef[0] + coef[1] + coef[2])))
    np.save(a.out, flat)
    json.dump(report, open(os.path.splitext(a.out)[0] + ".json", "w"), indent=1)
    for k, v in report.items():
        print(f"{k}: corner brightness {100 * v['corner_falloff']:.0f}% of centre")
    small = cv2.resize(flat, (600, int(600 * H / W)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.splitext(a.out)[0] + "_preview.png", (np.clip(small, 0, 1) * 255).astype(np.uint8))


if __name__ == "__main__":
    main()
