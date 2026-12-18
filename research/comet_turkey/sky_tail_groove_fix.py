#!/usr/bin/env python3
"""
Fill the dark groove that the comet subtraction left in the sky layer along the tail (sky = star stack minus the
comet smeared along its track; on one side a little too much was taken off). In tail coordinates (t along the
tail from the head, p across it), the starless background of the sky layer inside |p| < P is replaced by a linear
interpolation between the medians of two bands just outside it; stars and grain are kept (sky - low + target).
Input/output: 32-bit sky layers with sRGB-decoded values, upright frame. Never overwrites.

Usage: sky_tail_groove_fix.py IN_32bit.tif OUT_DIR NAME HX HY ANGLE_DEG [--t0 -200 --t1 1700 --P 330 --band 140]
"""
import argparse, os, sys, numpy as np, cv2, tifffile
ap = argparse.ArgumentParser(); ap.add_argument("inp"); ap.add_argument("out"); ap.add_argument("name")
ap.add_argument("hx", type=float); ap.add_argument("hy", type=float); ap.add_argument("ang", type=float)
ap.add_argument("--t0", type=float, default=-200); ap.add_argument("--t1", type=float, default=1700)
ap.add_argument("--P", type=float, default=330); ap.add_argument("--band", type=float, default=140)
a = ap.parse_args()
o32 = os.path.join(a.out, f"{a.name}_32bit.tif"); o16 = os.path.join(a.out, f"{a.name}_16bit.tif")
if os.path.exists(o32) or os.path.exists(o16): sys.exit("exists; never overwrite")
S = tifffile.imread(a.inp).astype(np.float32)[..., :3]; H, W = S.shape[:2]
q = 4; lq = cv2.resize(S, (W // q, H // q), interpolation=cv2.INTER_AREA)
for _ in range(3): lq = np.dstack([cv2.medianBlur(np.ascontiguousarray(lq[..., c]), 5) for c in range(3)])
low = cv2.resize(lq, (W, H), interpolation=cv2.INTER_LINEAR)
th = np.radians(a.ang); d = np.array([np.cos(th), np.sin(th)]); n = np.array([-d[1], d[0]])
# resample low into (t, p) grid, step 4 px
ts = np.arange(a.t0 - 300, a.t1 + 300, 4.0); Pm = a.P + a.band; ps = np.arange(-Pm, Pm + 1, 4.0)
T, Pp = np.meshgrid(ts, ps, indexing="ij")
U = (a.hx + T * d[0] + Pp * n[0]).astype(np.float32); V = (a.hy + T * d[1] + Pp * n[1]).astype(np.float32)
G = cv2.remap(low, U, V, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)            # (nt, np, 3)
lm = np.median(G[:, ps < -a.P], 1); rm = np.median(G[:, ps > a.P], 1)                    # side medians per t
k = 15; lm = np.dstack([cv2.blur(lm[:, c:c + 1], (1, k)) for c in range(3)])[:, 0]; rm = np.dstack([cv2.blur(rm[:, c:c + 1], (1, k)) for c in range(3)])[:, 0]
pl, pr = -(a.P + a.band / 2), a.P + a.band / 2
f = np.clip((ps - pl) / (pr - pl), 0, 1)
tgt = lm[:, None, :] * (1 - f[None, :, None]) + rm[:, None, :] * f[None, :, None]
dG = (tgt - G).astype(np.float32)                                                        # correction on the grid
# back to the image: (t, p) of every pixel near the tail
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
tt = (xx - a.hx) * d[0] + (yy - a.hy) * d[1]; pp = (xx - a.hx) * n[0] + (yy - a.hy) * n[1]
wt = np.clip((tt - a.t0) / 250, 0, 1) * np.clip((a.t1 - tt) / 300, 0, 1)
wp = np.clip((a.P + a.band / 2 - np.abs(pp)) / (a.band / 2 + 1e-6), 0, 1)
w = (0.5 - 0.5 * np.cos(np.pi * wt)) * (0.5 - 0.5 * np.cos(np.pi * wp))
gi = ((tt - ts[0]) / 4).astype(np.float32); gj = ((pp - ps[0]) / 4).astype(np.float32)
corr = cv2.remap(dG, gj, gi, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
out = S + corr * w[..., None]
os.makedirs(a.out, exist_ok=True)
enc = lambda x: np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(np.clip(x, 0, None), 1 / 2.4) - 0.055)
tifffile.imwrite(o32, out.astype(np.float32), photometric="rgb", compression="zlib")
tifffile.imwrite(o16, (np.clip(enc(out), 0, 1) * 65535 + 0.5).astype(np.uint16), photometric="rgb", compression="zlib")
m = w > 0.5; print(f"filled area {100 * float((w > 0.01).mean()):.2f}% of the frame; mean |correction| inside {float(np.abs(corr[m]).mean()):.5f} (sky median {float(np.median(S)):.5f})")
