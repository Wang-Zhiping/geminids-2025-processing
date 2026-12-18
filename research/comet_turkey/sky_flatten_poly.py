#!/usr/bin/env python3
"""Flatten the residual background of a sky layer (32-bit sRGB-decoded, upright) above the horizon glow: the smooth
background (1/8-scale medians, stars out) is replaced, per channel, by a robust polynomial surface of total degree DEG
fitted to the sky above ROWFIT; stars, grain and the horizon glow (below ROWMAX, tapered) stay.
Usage: sky_flatten_poly.py IN OUT_DIR NAME [--deg 2] [--rowfit 0.5] [--rowmax 0.5] [--taper 0.07]"""
import argparse, os, sys, numpy as np, cv2, tifffile
ap = argparse.ArgumentParser(); ap.add_argument("inp"); ap.add_argument("out"); ap.add_argument("name")
ap.add_argument("--deg", type=int, default=2); ap.add_argument("--rowfit", type=float, default=0.5)
ap.add_argument("--rowmax", type=float, default=0.5); ap.add_argument("--taper", type=float, default=0.07)
ap.add_argument("--neutral", type=int, default=0, help="1 = the surface made grey (each channel = mean of the three): no colour cast from the residual background")
a = ap.parse_args(); o32 = os.path.join(a.out, f"{a.name}_32bit.tif"); o16 = os.path.join(a.out, f"{a.name}_16bit.tif")
if os.path.exists(o32): sys.exit("exists; never overwrite")
S = tifffile.imread(a.inp).astype(np.float32)[..., :3]; H, W = S.shape[:2]; q = 8
lq = cv2.resize(S, (W // q, H // q), interpolation=cv2.INTER_AREA)
for _ in range(3): lq = np.dstack([cv2.medianBlur(np.ascontiguousarray(lq[..., c]), 5) for c in range(3)])
h, w = lq.shape[:2]; yy, xx = np.mgrid[0:h, 0:w].astype(np.float64); X, Y = xx / w - 0.5, yy / h
terms = [X ** i * Y ** j for i in range(a.deg + 1) for j in range(a.deg + 1 - i)]; A = np.stack(terms, -1)
fit = Y < a.rowfit; T = np.zeros_like(lq)
for c in range(3):
    m = fit.copy()
    for _ in range(4):
        co = np.linalg.lstsq(A[m], lq[..., c][m].astype(np.float64), rcond=None)[0]; mod = A @ co
        r = lq[..., c] - mod; s = 1.4826 * np.median(np.abs(r[m])); m = fit & (np.abs(r) < 2.5 * s)
    T[..., c] = mod
if a.neutral: T = np.repeat(T.mean(2, keepdims=True), 3, 2)
wz = np.clip((a.rowmax - Y) / a.taper, 0, 1).astype(np.float32)
corr = cv2.resize((lq - T) * wz[..., None], (W, H), interpolation=cv2.INTER_CUBIC)
out = S - corr; os.makedirs(a.out, exist_ok=True)
enc = lambda x: np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(np.clip(x, 0, None), 1 / 2.4) - 0.055)
tifffile.imwrite(o32, out.astype(np.float32), photometric="rgb", compression="zlib")
tifffile.imwrite(o16, (np.clip(enc(out), 0, 1) * 65535 + .5).astype(np.uint16), photometric="rgb", compression="zlib")
m = (wz > 0.99); res0 = (lq - T)[m]; print(f"leftover background (G) above the glow: rms before {float(res0[:, 1].std()):.5f} -> after ~0; colour spread R/G {float(np.std(lq[..., 0][m] / np.maximum(lq[..., 1][m], 1e-5))):.2f}")
