#!/usr/bin/env python3
"""Grain for a smooth patch of the sky layer (few frames / filled sky): inside the zone the missing grain is added from
open sky at the same height, SHIFT px to the left (stars clipped out of the source, so no star is copied); only the
deficit sqrt(target^2 - local^2) is added, the level does not change. 32-bit sRGB-decoded in and out; never overwrites.
Usage: sky_zone_grain.py IN_32bit.tif ALPHA.npy OUT_DIR NAME --x0 --x1 --y0 --y1 --shift"""
import argparse, os, sys, numpy as np, cv2, tifffile
ap = argparse.ArgumentParser(); ap.add_argument("inp"); ap.add_argument("alpha"); ap.add_argument("out"); ap.add_argument("name")
for k in ("x0", "x1", "y0", "y1", "shift"): ap.add_argument("--" + k, type=int, required=True)
a = ap.parse_args(); o32 = os.path.join(a.out, f"{a.name}_32bit.tif"); o16 = os.path.join(a.out, f"{a.name}_16bit.tif")
if os.path.exists(o32): sys.exit("exists; never overwrite")
S = tifffile.imread(a.inp).astype(np.float32)[..., :3]; H, W = S.shape[:2]; al = np.load(a.alpha).astype(np.float32)
enc = lambda x: np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(np.clip(x, 0, None), 1 / 2.4) - 0.055)
dec = lambda v: np.where(v <= 0.04045, v / 12.92, np.power((np.clip(v, 0, None) + 0.055) / 1.055, 2.4))
E = enc(S).astype(np.float32); hp = E - cv2.GaussianBlur(E, (0, 0), 3)
sg = 1.4826 * np.median(np.abs(hp[a.y0:a.y1, a.x0 - a.shift:a.x1 - a.shift]))
src = np.roll(np.clip(hp, -3 * sg, 3 * sg), a.shift, axis=1)
star = cv2.dilate((np.abs(hp).max(2) > 4 * sg).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0     # local stars not counted as grain
loc = np.where(star[..., None], 0, hp); nloc = cv2.GaussianBlur((~star).astype(np.float32), (0, 0), 12)
lstd = np.sqrt(cv2.GaussianBlur(loc[..., 1] ** 2, (0, 0), 12) / np.maximum(nloc, 0.05))
sstd = np.sqrt(cv2.GaussianBlur(src[..., 1] ** 2, (0, 0), 12))
k = np.sqrt(np.clip(sstd ** 2 - lstd ** 2, 0, None)) / np.maximum(sstd, 1e-4)
zone = np.zeros((H, W), np.float32); zone[a.y0:a.y1, a.x0:a.x1] = 1; zone = cv2.GaussianBlur(zone, (0, 0), 50)
Eo = E + (np.clip(k, 0, 1) * zone)[..., None] * src
out = dec(Eo).astype(np.float32); os.makedirs(a.out, exist_ok=True)
tifffile.imwrite(o32, out, photometric="rgb", compression="zlib")
tifffile.imwrite(o16, (np.clip(Eo, 0, 1) * 65535 + .5).astype(np.uint16), photometric="rgb", compression="zlib")
m = (zone > 0.9) & (al < 0.01) & ~star; h2 = Eo - cv2.GaussianBlur(Eo, (0, 0), 3)
print(f"grain in the zone (G, display): before {float(hp[..., 1][m].std()):.4f} after {float(np.clip(h2[..., 1], -3 * sg, 3 * sg)[m].std()):.4f}; source {sg:.4f} (robust)")
