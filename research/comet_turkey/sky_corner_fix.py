#!/usr/bin/env python3
"""
Remove a corner glow (vignetting over-correction / flare) from a delivered sky layer (32-bit sRGB-decoded, upright).
The smooth background (stars out, 1/8-scale medians) in elliptical corner zones is replaced by a per-channel
plane (not below the sky just outside the zones) fitted to the upper sky outside those zones; stars and grain stay (S - w*(low - T)).
The horizon glow is not touched (fit and correction only above ROWFRAC of the height).
Usage: sky_corner_fix.py IN_32bit.tif OUT_DIR NAME [--zone cx cy rx ry]... [--rowfrac 0.5]
  zones in fractions of width/height, e.g. --zone 0 0 0.45 0.28 (top-left)
"""
import argparse, os, sys, numpy as np, cv2, tifffile
ap = argparse.ArgumentParser(); ap.add_argument("inp"); ap.add_argument("out"); ap.add_argument("name")
ap.add_argument("--zone", type=float, nargs=4, action="append", default=[]); ap.add_argument("--rowfrac", type=float, default=0.5)
a = ap.parse_args()
o32 = os.path.join(a.out, f"{a.name}_32bit.tif"); o16 = os.path.join(a.out, f"{a.name}_16bit.tif")
if os.path.exists(o32) or os.path.exists(o16): sys.exit("exists; never overwrite")
S = tifffile.imread(a.inp).astype(np.float32)[..., :3]; H, W = S.shape[:2]; q = 8
lq = cv2.resize(S, (W // q, H // q), interpolation=cv2.INTER_AREA)
for _ in range(3): lq = np.dstack([cv2.medianBlur(np.ascontiguousarray(lq[..., c]), 5) for c in range(3)])
h, w = lq.shape[:2]; yy, xx = np.mgrid[0:h, 0:w].astype(np.float64); X = xx / w; Y = yy / h
zone = np.zeros((h, w), np.float32)
for cx, cy, rx, ry in a.zone:
    r = np.sqrt(((X - cx) / rx) ** 2 + ((Y - cy) / ry) ** 2); zone = np.maximum(zone, np.clip((1.25 - r) / 0.5, 0, 1).astype(np.float32))
fitm = (Y < a.rowfrac) & (zone == 0)
A = np.stack([np.ones_like(X), X, Y], -1)
T = np.zeros_like(lq)
for c in range(3):
    m = fitm.copy()
    for _ in range(3):
        co = np.linalg.lstsq(A[m], lq[..., c][m].astype(np.float64), rcond=None)[0]; mod = A @ co
        res = lq[..., c] - mod; s = 1.4826 * np.median(np.abs(res[m])); m = fitm & (np.abs(res) < 3 * s)
    near = fitm & (cv2.dilate((zone > 0).astype(np.uint8), np.ones((31, 31), np.uint8)) > 0)
    T[..., c] = np.maximum(mod, np.percentile(lq[..., c][near], 25))
wz = zone * np.clip((a.rowfrac - Y) / 0.1, 0, 1).astype(np.float32)
wz = cv2.GaussianBlur(wz, (0, 0), 6)
corr = cv2.resize((lq - T) * wz[..., None], (W, H), interpolation=cv2.INTER_CUBIC)
out = S - corr
os.makedirs(a.out, exist_ok=True)
enc = lambda x: np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(np.clip(x, 0, None), 1 / 2.4) - 0.055)
tifffile.imwrite(o32, out.astype(np.float32), photometric="rgb", compression="zlib")
tifffile.imwrite(o16, (np.clip(enc(out), 0, 1) * 65535 + 0.5).astype(np.uint16), photometric="rgb", compression="zlib")
zz = wz > 0.5
print(f"corrected area {100 * float((cv2.resize(wz, (W, H)) > 0.01).mean()):.1f}% of the frame; in the zones G before {float(lq[..., 1][zz].mean()):.5f} after {float((lq[..., 1] - (lq[..., 1] - T[..., 1]) * wz)[zz].mean()):.5f}, surface {float(T[..., 1][zz].mean()):.5f}")
