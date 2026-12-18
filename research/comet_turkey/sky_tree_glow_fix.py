#!/usr/bin/env python3
"""
Replace the sky layer round the tree with the horizon glow interpolated sideways (upright frame, row by row).

The tree moves against the tracked stars and leaves a zone without sky glow in the star-aligned stack. Inside a box
round the tree (columns U0..U1, from row V0 down) the smooth sky (stars out: medians at 1/4 scale) is replaced, row by
row, by a linear interpolation between the sky just left and right of the box (only rows above the ridge on that
side); stars and grain of the sky pixels stay, tree pixels get the glow only (the landscape covers them). Filled data.
Reads a delivered sky layer (32-bit, sRGB-decoded values) and writes a new 32-bit and 16-bit layer; never overwrites.

Usage: sky_tree_glow_fix.py DELIVERY_DIR OUT_DIR U0 U1 V0
"""
import os, sys, numpy as np, cv2, tifffile
src, out, U0, U1, V0 = sys.argv[1], sys.argv[2], *map(int, sys.argv[3:6])
tag = sys.argv[6] if len(sys.argv) > 6 else ""
o32 = os.path.join(out, f"图层1_星空_无彗星_无树影{tag}_32bit.tif"); o16 = os.path.join(out, f"图层1_星空_无彗星_无树影{tag}_16bit.tif")
if os.path.exists(o32) or os.path.exists(o16): sys.exit("exists; never overwrite")
S = tifffile.imread(os.path.join(src, "图层1_星空_无彗星_32bit.tif")).astype(np.float32)[..., :3]
s16 = tifffile.imread(os.path.join(src, "图层1_星空_无彗星_16bit.tif"))[..., :3].astype(np.float32) / 65535
enc = lambda x: np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(np.clip(x, 0, None), 1 / 2.4) - 0.055)
print("check 16-bit = sRGB(32-bit): max diff", float(np.abs(enc(S[::50, ::50]) - s16[::50, ::50]).max()))
al = tifffile.imread(os.path.join(src, "图层4_地景_初步抠图_透明底_16bit.tif"))[..., 3].astype(np.float32) / 65535
H, W = al.shape; g = al > 0.5
first = np.array([np.argmax(g[:, u]) if g[:, u].any() else H for u in range(W)])
q = 4; Sq = cv2.resize(S, (W // q, H // q), interpolation=cv2.INTER_AREA)
for _ in range(3): Sq = np.dstack([cv2.medianBlur(np.ascontiguousarray(Sq[..., c]), 5) for c in range(3)])
low = cv2.resize(Sq, (W, H), interpolation=cv2.INTER_LINEAR)
BW = 300                                                                      # reference band width
def ref(v, ua, ub):
    us = np.arange(max(ua, 0), min(ub, W)); us = us[first[us] > v + 40]
    return np.median(low[v, us], 0) if len(us) > 20 else None
new = S.copy(); wz = np.zeros((H, W), np.float32); uu = np.arange(U0, U1).astype(np.float32); f_ = (uu - U0) / (U1 - U0)
prevL = prevR = None
ridge = first.astype(np.float32).copy()                                      # ridge without the tree: tree columns (top far above
base = np.array([np.median(ridge[max(u - 600, 0):u + 600]) for u in range(W)])  # the local ridge) interpolated across
tree = ridge < np.percentile(ridge, 50) - 120
tree = cv2.dilate(tree.reshape(1, -1).astype(np.uint8), np.ones((1, 121), np.uint8)).ravel() > 0
ridge[tree] = np.interp(np.where(tree)[0], np.where(~tree)[0], ridge[~tree])
vmax = int(min(H, ridge[U0:U1].max() + 80)); DV = 1400                       # below the ridge: untouched (landscape covers it)
tex = S - low                                                                 # small scale: stars and grain
for v in range(V0, vmax):
    L = ref(v, U0 - BW, U0); R = ref(v, U1, U1 + BW)
    # a side that has reached the ground keeps its last sky value (no jump to the other side's glow)
    L = L if L is not None else (prevL if prevL is not None else R); R = R if R is not None else (prevR if prevR is not None else L)
    if L is None: continue
    prevL, prevR = L, R
    tg = (1 - f_)[:, None] * L[None] + f_[:, None] * R[None]
    row = S[v, U0:U1]; lw = low[v, U0:U1]; sk = (~g[v, U0:U1])[:, None]
    st_ = tex[v - DV, U0:U1] if v - DV >= 0 else 0                         # stars for the tree pixels: from 1400 px higher up
    new[v, U0:U1] = np.where(sk, row - lw + tg, tg + st_)
    wz[v, U0:U1] = np.clip((v - V0) / 400, 0, 1) * np.clip((ridge[U0:U1] + 80 - v) / 60, 0, 1)
ew = np.clip(np.minimum(np.arange(W) - U0, U1 - np.arange(W)) / 150, 0, 1).astype(np.float32)
wz = cv2.GaussianBlur(wz * ew[None, :], (0, 0), 8)[..., None]
R_ = (S * (1 - wz) + new * wz).astype(np.float32)
os.makedirs(out, exist_ok=True)
tifffile.imwrite(o32, R_, photometric="rgb", compression="zlib")
tifffile.imwrite(o16, (np.clip(enc(R_), 0, 1) * 65535 + 0.5).astype(np.uint16), photometric="rgb", compression="zlib")
print(f"filled box u {U0}..{U1}, v {V0}..{H}: {100 * float((wz[..., 0] > 0.01).mean()):.1f}% of the frame (filled data)")
