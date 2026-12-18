#!/usr/bin/env python3
"""
Better cut-out of the ground (tree, ridge, small trees) for the tracked-comet pictures, in the upright frame.
Model per pixel: I = a F + (1 - a) B (linear ground stack). B = sky behind the ground, extended from sure sky into the
ground by inpainting at 1/8 scale; F = local ground colour, extended from sure ground outward (normalized blur).
a = projection of I - B on F - B, only in a band round the old edge; sure ground 1, sure sky 0.
The ground colour at the edge is unmixed (I - (1 - a) B) / a, so no sky rim stays. Display values of the ground via a
per-channel lookup raw -> delivered ground layer, fitted on deep ground.
Writes OUT/ground_rgba_16bit.tif (display RGB + alpha), OUT/alpha.npy, OUT/review.jpg (composite), tiles; never overwrites.

Usage: ground_matte.py GROUND_RAW DELIVERY_DIR SKY16 OUT [--band 60] [--sure-sky 0.97] [--min-alpha 0.1] [--feather 0.8]
        [--edge-pull 0] [--gamma 1.0]
"""
import argparse, os, sys, json, numpy as np, cv2, tifffile
ap = argparse.ArgumentParser()
ap.add_argument("raw"); ap.add_argument("dlv"); ap.add_argument("sky16"); ap.add_argument("out")
ap.add_argument("--band", type=int, default=60, help="half width (px) of the unknown band round the old edge")
ap.add_argument("--min-alpha", type=float, default=0.10); ap.add_argument("--feather", type=float, default=0.8)
ap.add_argument("--fg-sigma", type=float, default=12.0); ap.add_argument("--edge-pull", type=float, default=0.0,
                help="alpha shifted down by this (0..0.3): pulls a weak edge in")
ap.add_argument("--gamma", type=float, default=1.0, help="alpha ** gamma in the band (>1 = thinner fringes)")
ap.add_argument("--glow", type=float, default=0.6)
ap.add_argument("--grow", type=int, default=15, help="alpha may extend at most this many px beyond the old edge into the sky")
a = ap.parse_args()
if os.path.exists(os.path.join(a.out, "ground_rgba_16bit.tif")): sys.exit("exists; never overwrite")
os.makedirs(a.out, exist_ok=True)
rd = lambda p: tifffile.imread(p)
g = np.nan_to_num(rd(a.raw).astype(np.float32)); Hs, gw = g.shape[:2]
can = np.zeros((Hs, 7040, 3), np.float32); can[:, :gw] = g
I = np.ascontiguousarray(np.rot90(can[140:-140, 140:-140], 1)); H, W = I.shape[:2]; del can
valid = np.zeros((H, W), bool); valid[(6760 - 1) - (gw - 1 - 140):, :] = True
gnd_old = rd(os.path.join(a.dlv, "图层4_地景_初步抠图_透明底_16bit.tif")).astype(np.float32) / 65535
A0 = gnd_old[..., 3]; D4 = gnd_old[..., :3]; del gnd_old
# ---- display lookup raw -> delivered ground (deep ground, per channel, binned medians)
deep = (cv2.erode((A0 > 0.999).astype(np.uint8), np.ones((41, 41), np.uint8)) > 0) & valid
lut = []
for c in range(3):
    x = I[..., c][deep][::7]; y = D4[..., c][deep][::7]; qs = np.percentile(x, np.linspace(0.5, 99.9, 120))
    ym = [np.median(y[(x >= lo) & (x < hi)]) if ((x >= lo) & (x < hi)).sum() > 20 else np.nan for lo, hi in zip(qs[:-1], qs[1:])]
    xm = 0.5 * (qs[:-1] + qs[1:]); ok = ~np.isnan(ym); xm, ym = xm[ok], np.maximum.accumulate(np.array(ym)[ok])
    lut.append((xm, ym))
def disp(X):
    out = np.empty_like(X)
    for c in range(3):
        xm, ym = lut[c]; lo = np.interp(X[..., c], xm, ym)
        hi = X[..., c] > xm[-1]; out[..., c] = np.where(hi, ym[-1] + (X[..., c] - xm[-1]) * (ym[-1] - ym[-2]) / max(xm[-1] - xm[-2], 1e-9), lo)
        lo_ = X[..., c] < xm[0]; out[..., c] = np.where(lo_, ym[0] * np.clip(X[..., c] / max(xm[0], 1e-9), 0, 1), out[..., c])
    return np.clip(out, 0, 1)
# ---- trimap from the old alpha
sure_g = (cv2.erode((A0 > 0.98).astype(np.uint8), np.ones((2 * a.band + 1,) * 2, np.uint8)) > 0)
sure_s = (cv2.erode((A0 < 0.02).astype(np.uint8), np.ones((2 * a.band + 1,) * 2, np.uint8)) > 0) & valid
unk = valid & ~sure_g & ~sure_s
reach = cv2.dilate((A0 > 0.5).astype(np.uint8), np.ones((2 * a.grow + 1,) * 2, np.uint8)) > 0
# ---- B: sky behind, from sure sky (star trails out by a median at 1/4, then inpaint at 1/8)
q = 8; Iq = cv2.resize(I, (W // q, H // q), interpolation=cv2.INTER_AREA)
Iq = np.dstack([cv2.medianBlur(np.ascontiguousarray(Iq[..., c]), 5) for c in range(3)])
mq = cv2.resize(sure_s.astype(np.uint8), (W // q, H // q), interpolation=cv2.INTER_NEAREST)
mq = cv2.erode(mq, np.ones((3, 3), np.uint8))
hole = ((mq == 0) & (cv2.resize(valid.astype(np.uint8), (W // q, H // q), interpolation=cv2.INTER_NEAREST) > 0)).astype(np.uint8)
Bq = np.dstack([cv2.inpaint(np.ascontiguousarray(Iq[..., c]), hole, 25, cv2.INPAINT_TELEA) for c in range(3)])
Bq = cv2.GaussianBlur(Bq, (0, 0), 1.5)
B = cv2.resize(Bq, (W, H), interpolation=cv2.INTER_CUBIC)
# ---- F: ground colour near the edge, from sure ground (normalized blur, two scales)
wf = sure_g.astype(np.float32)
def nblur(X, w, s):
    den = cv2.GaussianBlur(w, (0, 0), s); return np.dstack([cv2.GaussianBlur(X[..., c] * w, (0, 0), s) for c in range(3)]) / np.maximum(den, 1e-4)[..., None], den
# ground near the edge is the dark tree / ridge: use the darker half of sure ground for the colour
Lm = I.mean(2); dark = wf * (Lm < cv2.GaussianBlur(Lm * wf, (0, 0), 25) / np.maximum(cv2.GaussianBlur(wf, (0, 0), 25), 1e-4))
F1, d1 = nblur(I, dark + 0.05 * wf, a.fg_sigma); F2, d2 = nblur(I, dark + 0.05 * wf, 6 * a.fg_sigma)
F = np.where((d1 > 0.02)[..., None], F1, F2)
# ---- alpha in the band
dFB = F - B; num = ((I - B) * dFB).sum(2); den = (dFB * dFB).sum(2)
al = np.clip(num / np.maximum(den, 1e-10), 0, 1)
al = np.where(den < (0.15 * B.mean(2)) ** 2 * 3, (A0 > 0.5).astype(np.float32), al)   # no contrast: keep the old cut
al = np.clip((al - a.edge_pull) / max(1 - a.edge_pull, 1e-6), 0, 1) ** a.gamma
al[al < a.min_alpha] = 0
al = np.where(sure_g, 1.0, np.where(sure_s | ~valid | ~reach, 0.0, al)).astype(np.float32)
al = np.where(unk, cv2.GaussianBlur(al, (0, 0), a.feather), al).astype(np.float32)
# below the sure ground (the ground plane) always 1: fill holes of the ground mask
# remove specks in the sky: alpha components not touching sure ground
lab_n, lab = cv2.connectedComponents((al > 0.05).astype(np.uint8), connectivity=8)
keep = np.zeros(lab_n, bool); keep[np.unique(lab[sure_g])] = True; keep[0] = False
al = np.where(keep[lab], al, 0).astype(np.float32)
# ---- unmixed ground colour
aa = np.maximum(al, 1e-3)[..., None]
Fu = (I - (1 - al)[..., None] * B) / aa
wmix = np.clip((al - 0.15) / 0.35, 0, 1)[..., None]
Fu = np.clip(wmix * Fu + (1 - wmix) * F, 0, None)
edge = unk & (al > 0) & (al < 0.98)
we = cv2.GaussianBlur(edge.astype(np.float32), (0, 0), 1.0)[..., None]
gnd = np.clip(D4 + we * (disp(Fu) - disp(I)), 0, 1).astype(np.float32)   # only the edge, as a change: lookup errors cancel
# ---- review composite: alpha*ground + (1-alpha)*clip(sky + dust + ion + glow*skylight)
r16 = lambda nm: rd(os.path.join(a.dlv, nm))[..., :3].astype(np.float32) / 65535
skyc = np.clip(rd(a.sky16)[..., :3].astype(np.float32) / 65535 + r16("图层2_彗星_尘埃尾_黑底_线性减淡_16bit.tif") + r16("图层3_彗星_离子尾_颜色分解_黑底_线性减淡_16bit.tif")
               + a.glow * r16("图层6_天光_取自相机原图_黑底_线性减淡_16bit.tif"), 0, 1)
comp = al[..., None] * gnd + (1 - al[..., None]) * skyc
u16 = lambda x: (np.clip(x, 0, 1) * 65535 + .5).astype(np.uint16)
tifffile.imwrite(os.path.join(a.out, "ground_rgba_16bit.tif"), np.dstack([u16(gnd), u16(al)]), photometric="rgb", extrasamples=["unassalpha"], compression="zlib")
np.save(os.path.join(a.out, "alpha.npy"), al.astype(np.float16))
cv2.imwrite(os.path.join(a.out, "review.jpg"), (comp * 255 + .5).astype(np.uint8)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
np.save(os.path.join(a.out, "review_L_alpha.npy"), (al > 0.5))
json.dump(vars(a), open(os.path.join(a.out, "params.json"), "w"), ensure_ascii=False, indent=1)
print(f"band pixels {int(unk.sum())}; alpha changed (|d|>0.1) in {int((np.abs(al - A0) > 0.1).sum())} px; old/new ground area {float((A0 > 0.5).mean()):.4f}/{float((al > 0.5).mean()):.4f}")
