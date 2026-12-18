#!/usr/bin/env python3
"""Flatten a side glow in a sky layer (32-bit sRGB-decoded, upright): inside an elliptical zone the smooth background
(1/8-scale medians, stars out) is set, row by row, to the median of the central columns of the same row; stars and
grain stay. Usage: sky_side_flatten.py IN OUT_DIR NAME --zone cx cy rx ry [--c0 0.35 --c1 0.6] [--rowmax 0.5]"""
import argparse, os, sys, numpy as np, cv2, tifffile
ap = argparse.ArgumentParser(); ap.add_argument("inp"); ap.add_argument("out"); ap.add_argument("name")
ap.add_argument("--zone", type=float, nargs=4, required=True); ap.add_argument("--c0", type=float, default=0.35); ap.add_argument("--c1", type=float, default=0.6)
ap.add_argument("--rowmax", type=float, default=0.5)
a = ap.parse_args(); o32 = os.path.join(a.out, f"{a.name}_32bit.tif"); o16 = os.path.join(a.out, f"{a.name}_16bit.tif")
if os.path.exists(o32): sys.exit("exists; never overwrite")
S = tifffile.imread(a.inp).astype(np.float32)[..., :3]; H, W = S.shape[:2]; q = 8
lq = cv2.resize(S, (W // q, H // q), interpolation=cv2.INTER_AREA)
for _ in range(3): lq = np.dstack([cv2.medianBlur(np.ascontiguousarray(lq[..., c]), 5) for c in range(3)])
h, w = lq.shape[:2]
ref = np.median(lq[:, int(a.c0 * w):int(a.c1 * w)], 1)                       # (h, 3) per row
ref = np.dstack([cv2.GaussianBlur(ref[:, c:c + 1], (1, 0), 0, sigmaY=4) for c in range(3)])[:, 0]
yy, xx = np.mgrid[0:h, 0:w].astype(np.float32); X, Y = xx / w, yy / h; cx, cy, rx, ry = a.zone
r = np.sqrt(((X - cx) / rx) ** 2 + ((Y - cy) / ry) ** 2); wz = np.clip((1.2 - r) / 0.5, 0, 1) * np.clip((a.rowmax - Y) / 0.08, 0, 1)
wz = cv2.GaussianBlur(wz.astype(np.float32), (0, 0), 5)
corr = cv2.resize((lq - ref[:, None, :]) * wz[..., None], (W, H), interpolation=cv2.INTER_CUBIC)
out = S - corr; os.makedirs(a.out, exist_ok=True)
enc = lambda x: np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(np.clip(x, 0, None), 1 / 2.4) - 0.055)
tifffile.imwrite(o32, out.astype(np.float32), photometric="rgb", compression="zlib")
tifffile.imwrite(o16, (np.clip(enc(out), 0, 1) * 65535 + .5).astype(np.uint16), photometric="rgb", compression="zlib")
m = wz > 0.5; print(f"zone {100 * float((wz > 0.01).mean()):.1f}% of frame; G in zone before {float(lq[..., 1][m].mean()):.5f} after {float((lq[..., 1] - (lq[..., 1] - ref[:, None, 1]) * wz)[m].mean()):.5f}")
