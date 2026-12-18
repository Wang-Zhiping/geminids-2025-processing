#!/usr/bin/env python3
"""
Grain for the sky behind the tree crown: the sky there was filled smoothly (tree smear), so the crown gaps look flat.
Inside the crown zone the missing grain is added from open sky at the same height (shifted sideways); only the
deficit is added (sqrt(target^2 - local^2)), the level does not change. 32-bit sRGB-decoded sky layer in and out.
Usage: sky_gap_grain.py IN_32bit.tif ALPHA.npy OUT_DIR NAME --x0 1750 --x1 3350 --y0 3100 --y1 4400 --shift 1350
"""
import argparse, os, sys, numpy as np, cv2, tifffile
ap = argparse.ArgumentParser(); ap.add_argument("inp"); ap.add_argument("alpha"); ap.add_argument("out"); ap.add_argument("name")
for k, v in (("x0", 1750), ("x1", 3350), ("y0", 3100), ("y1", 4400), ("shift", 1350)): ap.add_argument("--" + k, type=int, default=v)
a = ap.parse_args()
o32 = os.path.join(a.out, f"{a.name}_32bit.tif"); o16 = os.path.join(a.out, f"{a.name}_16bit.tif")
if os.path.exists(o32): sys.exit("exists; never overwrite")
S = tifffile.imread(a.inp).astype(np.float32)[..., :3]; H, W = S.shape[:2]; al = np.load(a.alpha).astype(np.float32)
enc = lambda x: np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(np.clip(x, 0, None), 1 / 2.4) - 0.055)
E = enc(S).astype(np.float32)                                   # grain judged in display values
hp = E - cv2.GaussianBlur(E, (0, 0), 3)
lstd = np.sqrt(cv2.GaussianBlur(hp[..., 1] ** 2, (0, 0), 12))
src = np.roll(hp, a.shift, axis=1)                              # texture of the open sky to the left (same rows)
srcstd = np.sqrt(cv2.GaussianBlur(src[..., 1] ** 2, (0, 0), 12))
open_ = (al < 0.01)
tgt = np.zeros(H, np.float32)
for y in range(a.y0, a.y1):                                     # target grain per row: open sky just right of the crown
    r = hp[y, a.x1:min(W, a.x1 + 400), 1][open_[y, a.x1:min(W, a.x1 + 400)]]
    tgt[y] = np.std(r) if len(r) > 50 else 0
tgt = cv2.GaussianBlur(tgt.reshape(-1, 1), (0, 0), 30).ravel()
k = np.sqrt(np.clip(tgt[:, None] ** 2 - lstd ** 2, 0, None)) / np.maximum(srcstd, 1e-4)
zone = np.zeros((H, W), np.float32); zone[a.y0:a.y1, a.x0:a.x1] = 1
zone = cv2.GaussianBlur(zone, (0, 0), 40) * (cv2.GaussianBlur((al < 0.99).astype(np.float32), (0, 0), 2))
Eo = E + (np.clip(k, 0, 1.5) * zone)[..., None] * src
dec = lambda v: np.where(v <= 0.04045, v / 12.92, np.power((np.clip(v, 0, None) + 0.055) / 1.055, 2.4))
out = np.where(zone[..., None] > 0.001, dec(Eo), S).astype(np.float32)
os.makedirs(a.out, exist_ok=True)
tifffile.imwrite(o32, out, photometric="rgb", compression="zlib")
tifffile.imwrite(o16, (np.clip(enc(out), 0, 1) * 65535 + .5).astype(np.uint16), photometric="rgb", compression="zlib")
m = (zone > 0.5) & (al < 0.6); hp2 = enc(out)[..., 1] - cv2.GaussianBlur(enc(out)[..., 1].astype(np.float32), (0, 0), 3)
print(f"grain in crown gaps (G, display) before {float(hp[..., 1][m].std()):.4f} after {float(hp2[m].std()):.4f}; target {float(np.median(tgt[a.y0:a.y1])):.4f}")
