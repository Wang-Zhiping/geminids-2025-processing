#!/usr/bin/env python3
"""Ground layer (RGBA, 16-bit, display values): pale sky-coloured rim just inside the cut-out edge removed.
Within BAND px of the edge, pixels brighter than the ground further inside (nearest solid-core colour, smoothed) are
pulled to that colour; darker pixels (branches, shadows) and alpha are untouched. Never overwrites.
Usage: ground_edge_decontam.py IN.tif OUT.tif [--core 10] [--band 16] [--thr 0.012]"""
import argparse, os, sys, numpy as np, cv2, tifffile
ap = argparse.ArgumentParser(); ap.add_argument("inp"); ap.add_argument("out")
ap.add_argument("--core", type=int, default=10); ap.add_argument("--band", type=int, default=16); ap.add_argument("--thr", type=float, default=0.012)
a = ap.parse_args()
if os.path.exists(a.out): sys.exit("exists; never overwrite")
g = tifffile.imread(a.inp).astype(np.float32) / 65535; rgb, al = g[..., :3], g[..., 3]
solid = (al > 0.98).astype(np.uint8)
core = cv2.erode(solid, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * a.core + 1, 2 * a.core + 1)))
_, lab = cv2.distanceTransformWithLabels(1 - core, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
ys, xs = np.nonzero(core); idx = np.zeros(lab.max() + 1, np.int64); idx[lab[ys, xs]] = np.arange(len(ys))
src = cv2.GaussianBlur(rgb, (0, 0), 4)                                   # core colour without grain
fill = src[ys[idx[lab]], xs[idx[lab]]]; fill = cv2.GaussianBlur(fill, (0, 0), 3)
dist_edge = cv2.distanceTransform((al > 0.5).astype(np.uint8), cv2.DIST_L2, 5)        # px inside the ground
wband = np.clip((a.band - dist_edge) / 4, 0, 1) * (core == 0)
L = rgb.mean(2); Lf = fill.mean(2)
grain = rgb - cv2.GaussianBlur(rgb, (0, 0), 2)
w = (wband * np.clip((cv2.GaussianBlur(L, (0, 0), 1.5) - Lf - a.thr) / a.thr, 0, 1)).astype(np.float32)
w = (cv2.GaussianBlur(w, (0, 0), 1.2) * (al > 0.004))[..., None]
out = rgb * (1 - w) + (fill + grain) * w
tifffile.imwrite(a.out, (np.clip(np.dstack([out, al]), 0, 1) * 65535 + .5).astype(np.uint16), photometric="rgb", extrasamples=[2], compression="zlib")
print(f"changed {100 * float((w > 0.05).mean()):.2f}% of the frame ({int((w > 0.05).sum())} px); mean darkening there {255 * float(((rgb - out).mean(2))[w[..., 0] > 0.05].mean()):.1f} levels")
