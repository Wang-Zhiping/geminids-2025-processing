#!/usr/bin/env python3
"""
Purple-fringe removal on a delivered sky layer (32-bit, sRGB-decoded values): the lens focuses red and blue a bit
wider than green, so every star has a red+blue (= purple) rim. Inside star footprints, the star signal above the
smooth background is tested per pixel for a magenta excess (both R and B above G): that excess is taken out of R
and B. Green, star size and the background stay as they are; stars that are really red or really blue (only one
of R, B above G) are not touched. Writes a new layer; never overwrites.

Usage: defringe_sky.py IN_32bit.tif OUT_DIR NAME [--strength 1.0]
"""
import argparse, os, sys, numpy as np, cv2, tifffile
ap = argparse.ArgumentParser(); ap.add_argument("inp"); ap.add_argument("out"); ap.add_argument("name"); ap.add_argument("--strength", type=float, default=1.0)
a = ap.parse_args()
o32 = os.path.join(a.out, f"{a.name}_32bit.tif"); o16 = os.path.join(a.out, f"{a.name}_16bit.tif")
if os.path.exists(o32) or os.path.exists(o16): sys.exit("exists; never overwrite")
S = tifffile.imread(a.inp).astype(np.float32)[..., :3]; H, W = S.shape[:2]
q = 8; bq = cv2.resize(S, (W // q, H // q), interpolation=cv2.INTER_AREA)
for _ in range(2): bq = np.dstack([cv2.medianBlur(np.ascontiguousarray(bq[..., c]), 5) for c in range(3)])
bg = cv2.resize(bq, (W, H), interpolation=cv2.INTER_LINEAR)
d = S - bg; L = d[..., 1]
n = 1.4826 * float(np.median(np.abs(L - np.median(L))))
star = cv2.dilate((cv2.GaussianBlur(L, (0, 0), 1.5) > 3 * n).astype(np.uint8), np.ones((7, 7), np.uint8)).astype(np.float32)
star = cv2.GaussianBlur(star, (0, 0), 1.5)
mag = np.clip(np.minimum(d[..., 0] - d[..., 1], d[..., 2] - d[..., 1]), 0, None) * star * a.strength
out = S.copy(); out[..., 0] -= mag; out[..., 2] -= mag
os.makedirs(a.out, exist_ok=True)
enc = lambda x: np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(np.clip(x, 0, None), 1 / 2.4) - 0.055)
tifffile.imwrite(o32, out.astype(np.float32), photometric="rgb", compression="zlib")
tifffile.imwrite(o16, (np.clip(enc(out), 0, 1) * 65535 + 0.5).astype(np.uint16), photometric="rgb", compression="zlib")
print(f"purple excess removed in {100 * float((mag > n).mean()):.2f}% of the pixels; mean removed (star pixels) {float(mag[star > 0.5].mean()):.5f}")
