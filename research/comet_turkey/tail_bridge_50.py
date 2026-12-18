#!/usr/bin/env python3
"""
Bridge the gap in the 50 mm comet tail with the 35 mm comet layer (same night, same tail).

The 50 mm tail is cut 1900..2250 px from the head where a sensor dust shadow sits (its correction flattened the tail
there). The 35 mm comet layer is resampled into the 50 mm upright frame through the two plate solutions and the comet's
motion (tail_bridge_probe.py writes the map), scaled per colour channel to the 50 mm tail just before and just after
the gap (linear in distance across the gap), smoothed to the 50 mm grain, and blended in over the gap with cosine
edges. Everything outside the gap is the 50 mm layer unchanged. This is borrowed data: reported as such.

Usage: tail_bridge_50.py LAYER50_DIR MAP_DIR OUT_DIR [--t0 1850 --t1 2300]
"""
import argparse, json, os, shutil, numpy as np, cv2, tifffile
ap = argparse.ArgumentParser(); ap.add_argument("l50"); ap.add_argument("mapdir"); ap.add_argument("out")
ap.add_argument("--t0", type=float, default=1850); ap.add_argument("--t1", type=float, default=2300); ap.add_argument("--edge", type=float, default=120); ap.add_argument("--force", action="store_true")
a = ap.parse_args()
if os.path.exists(os.path.join(a.out, "彗星图层_线性_32bit.tif")) and not a.force: raise SystemExit("output exists; refusing to overwrite")
os.makedirs(a.out, exist_ok=True)
c50 = tifffile.imread(os.path.join(a.l50, "彗星图层_线性_32bit.tif")).astype(np.float32)
m35 = tifffile.imread(os.path.join(a.mapdir, "c35_in50.tif")).astype(np.float32)
pr = json.load(open(os.path.join(a.mapdir, "probe.json")))
H, W = c50.shape[:2]; hx, hy = pr["h50"]; ang = np.radians(pr["ang"])
d = np.array([np.cos(ang), np.sin(ang)]); n = np.array([-d[1], d[0]])
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32); t = (xx - hx) * d[0] + (yy - hy) * d[1]; p = (xx - hx) * n[0] + (yy - hy) * n[1]
s50 = cv2.GaussianBlur(c50, (0, 0), 6); s35 = cv2.GaussianBlur(m35, (0, 0), 6)
core = np.abs(p) < 60 + 0.03 * np.clip(t, 0, None)
def ratio(lo, hi):
    m = core & (t > lo) & (t < hi) & (s35.mean(2) > 0)
    return s50[m].sum(0) / np.maximum(s35[m].sum(0), 1e-9)
kb = ratio(a.t0 - 450, a.t0 - 30); ka = ratio(a.t1 + 30, a.t1 + 450)
print("35->50 scale before the gap RGB", np.round(kb, 2), " after", np.round(ka, 2))
f = np.clip((t - a.t0) / (a.t1 - a.t0), 0, 1)[..., None]; k = (1 - f) * kb + f * ka
br = cv2.GaussianBlur(m35, (0, 0), 2.0) * k            # 35 mm is 1.4x coarser already; light smoothing against its noise
e = a.edge
# brightness along the tail: the 35 mm layer gives the shape across the tail; its level along the tail is set to the
# 50 mm tail interpolated (log-linear) between the two sides of the gap, so there is no bump or dip
def coremed(x, lo, hi): m = (np.abs(p) < 40) & (t > lo) & (t < hi); return float(np.median(cv2.GaussianBlur(x.mean(2), (0, 0), 4)[m]))
ya = coremed(c50, a.t0 - e - 150, a.t0 - e); yb = coremed(c50, a.t1 + e, a.t1 + e + 150)
ta, tb = a.t0 - e - 75, a.t1 + e + 75; Lb = cv2.GaussianBlur(br.mean(2), (0, 0), 4)
tbins = np.arange(a.t0 - e - 50, a.t1 + e + 51, 25); fac = []
for tt in tbins:
    m = (np.abs(p) < 40) & (np.abs(t - tt) < 25); act = float(np.median(Lb[m]))
    tgt = float(np.exp(np.log(ya) + (np.log(yb) - np.log(ya)) * np.clip((tt - ta) / (tb - ta), 0, 1)))
    fac.append(tgt / max(act, 1e-9))
fac = np.convolve(np.pad(np.array(fac), 2, mode="edge"), np.ones(5) / 5, mode="valid")
print("level factors along the gap:", " ".join(f"{v:.2f}" for v in fac[::2]))
br = br * np.interp(t, tbins, fac).astype(np.float32)[..., None]
wt = np.clip(np.minimum(t - (a.t0 - e), (a.t1 + e) - t) / e, 0, 1); wt = 0.5 - 0.5 * np.cos(np.pi * wt)
wp = np.clip((380 - np.abs(p)) / 120, 0, 1); w = (wt * wp).astype(np.float32)
# only the missing smooth tail light is added: the 50 mm grain and stars stay; shape (and level, set above) from 35 mm,
# colour from the 50 mm tail on both sides of the gap
lum = lambda x: x.mean(2)
def smooth_med(x, q=4):                                  # star residues out (median at 1/4 scale), then smooth
    h_, w_ = x.shape; y = cv2.resize(x.astype(np.float32), (w_ // q, h_ // q), interpolation=cv2.INTER_AREA)
    for _ in range(3): y = cv2.medianBlur(y, 5)
    return cv2.resize(cv2.GaussianBlur(y, (0, 0), 3), (w_, h_), interpolation=cv2.INTER_CUBIC)
Ls35 = smooth_med(lum(br)); Ls50 = cv2.GaussianBlur(lum(c50), (0, 0), 10)
side = (np.abs(p) < 80) & (((t > a.t0 - e - 300) & (t < a.t0 - e)) | ((t > a.t1 + e) & (t < a.t1 + e + 300)))
col = cv2.GaussianBlur(c50, (0, 0), 10)[side].sum(0); col = col / col.mean()
print("tail colour from the 50 mm sides (R:G:B / mean):", np.round(col, 3))
add = np.clip(Ls35 - Ls50, 0, None) * w
out = (c50 + add[..., None] * col[None, None, :]).astype(np.float32)
tifffile.imwrite(os.path.join(a.out, "彗星图层_线性_32bit.tif"), out)
src = os.path.join(a.l50, "彗星图层_未去背景_线性_32bit.tif")
if os.path.exists(src): shutil.copy(src, os.path.join(a.out, "彗星图层_未去背景_线性_32bit.tif"))
so = cv2.GaussianBlur(out.mean(2), (0, 0), 4); s0 = cv2.GaussianBlur(c50.mean(2), (0, 0), 4)
print("  t    before   after (median |p|<40)")
for tt in range(1500, 2800, 100):
    m = (np.abs(t - tt) < 20) & (np.abs(p) < 40); print(f"{tt:5d} {np.median(s0[m]):.5f} {np.median(so[m]):.5f}")
print(f"borrowed from 35 mm: {100 * float((w > 0.01).mean()):.2f}% of the frame (tail {a.t0:.0f}..{a.t1:.0f} px from the head, edges {e:.0f} px)")
# preview: comet layers before/after around the gap
y0, y1 = int(max(hy + (a.t0 - 700) * d[1] - 0, 0)), int(hy + (a.t1 + 700) * d[1]); 
cx0 = hx + (a.t0 + a.t1) / 2 * d[0]; cy0 = hy + (a.t0 + a.t1) / 2 * d[1]; R = 1100
xa, xb = int(max(cx0 - R, 0)), int(min(cx0 + R, W)); ya, yb = int(max(cy0 - R, 0)), int(min(cy0 + R, H))
def st(x): v = np.arcsinh(np.clip(x, 0, None) / 0.0004) / np.arcsinh(0.02 / 0.0004); return (np.clip(v, 0, 1)[..., ::-1] * 255).astype(np.uint8)
cv2.imwrite(os.path.join(a.out, "接尾_前后对比.jpg"), cv2.resize(np.hstack([st(c50[ya:yb, xa:xb]), st(out[ya:yb, xa:xb])]), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
json.dump(dict(t0=a.t0, t1=a.t1, edge=e, scale_before=kb.tolist(), scale_after=ka.tolist()), open(os.path.join(a.out, "接尾参数.json"), "w"), indent=1)
