#!/usr/bin/env python3
"""
Accurate sky/ground mask for each fixed-tripod segment (half-size, 255 = sky).

The camera does not move within a segment, so the median of frames spread over it keeps the ground
sharp and removes the stars (they move). On that median: smooth-sky + texture model -> coarse horizon
(landscape_stack.coarse_ground), then a dynamic-programming skyline that follows the real sky->ground edge
(landscape_stack.refine_ridge). A safety margin (--margin half-size px) is taken off the sky.

Usage:
  python sky_masks.py --dirs D.. --segments A:B .. --out MASKDIR [--n 15] [--margin 4]
"""
import argparse, glob, os

import cv2
import numpy as np

from landscape_stack import raw_info, read_cfa, refine_ridge


def ground_ridge(med, thr=0.06):
    """Per-column horizon (half-size rows; = height where there is no ground). Ground: pixels that deviate
    from a large-scale sky model (dark silhouette or lit snow) or are textured, connected to the bottom edge."""
    from scipy.ndimage import median_filter
    h, w = med.shape
    sc = 600 / w
    sm = cv2.resize(med, (600, int(h * sc)), interpolation=cv2.INTER_AREA).astype(np.float32)
    hs, ws = sm.shape
    bg = median_filter(sm, size=61, mode="nearest")
    for _ in range(2):                                   # re-estimate the sky with ground pixels filled in
        dev = sm / bg - 1
        g = np.abs(dev) > thr
        bg = median_filter(np.where(g, bg, sm), size=61, mode="nearest")
    dev = sm / bg - 1
    mu = cv2.blur(dev, (5, 5)); tex = np.sqrt(np.clip(cv2.blur(dev * dev, (5, 5)) - mu * mu, 0, None))
    sky_t = np.median(tex) + 8 * 1.4826 * np.median(np.abs(tex - np.median(tex)))
    g = ((np.abs(dev) > thr) | (tex > sky_t)).astype(np.uint8)
    g = cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    g = cv2.morphologyEx(g, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(g)
    keep = [i for i in range(1, n) if st[i, cv2.CC_STAT_TOP] + st[i, cv2.CC_STAT_HEIGHT] >= hs - 1
            and st[i, cv2.CC_STAT_AREA] >= 20]
    ground = np.isin(lab, keep)
    top = np.where(ground.any(0), np.argmax(ground, axis=0), hs).astype(np.float64)
    top = median_filter(top, size=3, mode="nearest")
    return np.interp(np.arange(w), (np.arange(ws) + 0.5) / sc - 0.5, top / sc)


def faint_ridge(med, r0, r1, jump=4, smooth=0.15, up_bias=0.3, sat=4.0):
    """Skyline of faint (hazy, distant) ridges: ground is slightly darker than the sky just above it.
    Signed vertical edge of the high-passed log image, followed by dynamic programming between rows r0..r1."""
    lg = np.log(np.clip(med, 1e-9, None)).astype(np.float32)
    hp = cv2.GaussianBlur(lg - cv2.GaussianBlur(lg, (0, 0), 30), (0, 0), 2.5)
    e = -cv2.Sobel(hp, cv2.CV_32F, 0, 1, ksize=5)          # bright above, dark below -> positive
    e = e[r0:r1]
    sig = 1.4826 * np.median(np.abs(e - np.median(e))) + 1e-12
    e = np.clip(e / sig, -3, sat)                             # in noise sigmas; strong edges saturate
    B = e.shape[0]
    cost = -e / sat + up_bias * (np.arange(B) / B)[:, None]     # prefer the highest continuous edge
    W = cost.shape[1]
    acc = cost[:, 0].copy(); back = np.zeros((B, W), np.int16)
    idx = np.arange(B)
    for x in range(1, W):
        best = np.full(B, np.inf); arg = np.zeros(B, np.int16)
        for d in range(-jump, jump + 1):
            src = idx - d
            ok = (src >= 0) & (src < B)
            c = np.full(B, np.inf); c[ok] = acc[src[ok]] + smooth * abs(d)
            upd = c < best; best[upd] = c[upd]; arg[upd] = src[upd]
        acc = best + cost[:, x]; back[:, x] = arg
    path = np.zeros(W, int); k = int(np.argmin(acc))
    for x in range(W - 1, -1, -1):
        path[x] = k; k = back[k, x]
    return (path + r0).astype(np.float32), e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True); ap.add_argument("--segments", nargs="+", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=15)
    ap.add_argument("--margin", type=int, default=4); ap.add_argument("--flat", default=None)
    ap.add_argument("--thr", type=float, default=0.06, help="relative deviation from the sky that counts as ground")
    ap.add_argument("--dp-from", type=int, default=0,
                    help="also follow the strongest edge (faint distant ridges) below this half-size row")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    files = sorted({f for d in a.dirs for f in glob.glob(os.path.join(d, "*")) if f.lower().endswith((".nef", ".arw"))},
                   key=os.path.basename)
    name = lambda p: os.path.splitext(os.path.basename(p))[0]
    for seg in a.segments:
        lo, hi = seg.split(":")
        sf = [p for p in files if lo <= name(p) <= hi]
        info = raw_info(sf[0]); H, W = info["H"], info["W"]
        pick = [sf[i] for i in np.linspace(0, len(sf) - 1, min(a.n, len(sf))).astype(int)]
        flat = np.load(a.flat) if a.flat else np.ones((H, W), np.float32)
        stack = np.stack([(read_cfa(p, H, W, info["black"], info["colors"]) / flat).reshape(H // 2, 2, W // 2, 2).sum(axis=(1, 3))
                          for p in pick])
        stack /= np.median(stack.reshape(len(pick), -1), axis=1)[:, None, None]     # exposure / sky level
        med = np.median(stack, axis=0).astype(np.float32)
        ridge = ground_ridge(med, a.thr)
        has = ridge < H // 2 - 2
        if has.any():                                      # follow the real edge where there is ground
            rr = refine_ridge(med, np.minimum(ridge, H // 2 - 1), band=30, jump=8)
            ridge = np.where(cv2.dilate(has.astype(np.uint8)[None], np.ones((1, 41), np.uint8))[0] > 0,
                             np.minimum(rr, ridge + 12), ridge)
        if a.dp_from:
            rd, e = faint_ridge(med, a.dp_from, H // 2 - 12)
            # keep the faint ridge only where it sits on a real edge (else the column has no faint ground)
            strength = cv2.blur(e[np.clip(rd.astype(int) - a.dp_from, 0, e.shape[0] - 1), np.arange(W // 2)][None], (61, 1))[0]
            rd = np.where(strength > 1.5, rd - 3, H // 2)
            ridge = np.minimum(ridge, rd)
        ridge = np.minimum(ridge, H // 2)
        rows = np.arange(H // 2)[:, None]
        sky = rows < (ridge[None, :] - a.margin)
        cv2.imwrite(os.path.join(a.out, f"skymask_{lo}_{hi}.png"), sky.astype(np.uint8) * 255)
        # check image
        v = med / np.percentile(med, 99.5)
        im = (np.clip(v, 0, 1) ** 0.5 * 255).astype(np.uint8)
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        im[~sky] = (im[~sky] * 0.5 + np.array([0, 0, 110])).astype(np.uint8)
        pts = np.column_stack([np.arange(W // 2), ridge]).astype(np.int32)
        cv2.polylines(im, [pts], False, (0, 255, 255), 2)
        cv2.imwrite(os.path.join(a.out, f"check_{lo}_{hi}.jpg"), cv2.resize(im, (1500, int(1500 * H / W))),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(f"{seg}: {len(pick)} frames, sky {100 * sky.mean():.1f}%, skyline rows {ridge.min():.0f}..{ridge.max():.0f}")


if __name__ == "__main__":
    main()
