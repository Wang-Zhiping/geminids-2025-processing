#!/usr/bin/env python3
"""
Edge refinement of the draft ground cut-out with a guided filter (He, Sun, Tang 2010) guided by the ground stack:
the old alpha is snapped to the real edges of the tree and ridge. Only a band of +-BAND px round the old edge can
change; deeper ground stays 1, open sky 0, so no patches can appear. Ground colour: the delivered ground layer; in
the soft edge the darker of ground and new sky (no bright rim, docs/matting.md). Specks not attached to the ground
are removed. Writes OUT/ground_rgba_16bit.tif, alpha.npy, review.jpg (+ review_L_alpha.npy); never overwrites.
Usage: ground_matte_gf.py GROUND_RAW DELIVERY_DIR SKY16 OUT [--r 6] [--eps 2e-3] [--band 15] [--pull 0] [--feather 0.7]
"""
import argparse, os, sys, json, numpy as np, cv2, tifffile
ap = argparse.ArgumentParser(); ap.add_argument("raw"); ap.add_argument("dlv"); ap.add_argument("sky16"); ap.add_argument("out")
ap.add_argument("--r", type=int, default=6); ap.add_argument("--eps", type=float, default=2e-3); ap.add_argument("--band", type=int, default=15)
ap.add_argument("--pull", type=float, default=0.0, help="alpha threshold shift: >0 pulls the edge into the ground")
ap.add_argument("--feather", type=float, default=0.7); ap.add_argument("--glow", type=float, default=0.6)
ap.add_argument("--keep-old", type=int, default=0, help="1 = keep the draft alpha (brightness-ratio cut) in the band; only specks, holes and the ground colour are cleaned")
ap.add_argument("--darker", type=int, default=1, help="1 = in the soft edge use min(ground, sky)")
a = ap.parse_args()
if os.path.exists(os.path.join(a.out, "ground_rgba_16bit.tif")): sys.exit("exists; never overwrite")
os.makedirs(a.out, exist_ok=True); rd = tifffile.imread
g = np.nan_to_num(rd(a.raw).astype(np.float32)); Hs, gw = g.shape[:2]
can = np.zeros((Hs, 7040, 3), np.float32); can[:, :gw] = g
I = np.ascontiguousarray(np.rot90(can[140:-140, 140:-140], 1)); H, W = I.shape[:2]; del can, g
gl = rd(os.path.join(a.dlv, "图层4_地景_初步抠图_透明底_16bit.tif")).astype(np.float32) / 65535
A0 = np.ascontiguousarray(gl[..., 3]); D4 = np.ascontiguousarray(gl[..., :3]); del gl
# guide: log luminance, normalised by its spread near the edge
Lg = np.log(np.maximum(I.mean(2), 1e-5)).astype(np.float32)
k = np.ones((2 * a.band + 1,) * 2, np.uint8); m = (A0 > 0.5).astype(np.uint8)
band = (cv2.dilate(m, k) > 0) & (cv2.erode(m, k) == 0)
lo, hi = np.percentile(Lg[band], [1, 99]); G = np.clip((Lg - lo) / (hi - lo), 0, 1).astype(np.float32)
bf = lambda x: cv2.boxFilter(x, -1, (2 * a.r + 1,) * 2)
p = (A0 > 0.5).astype(np.float32)
mI, mp = bf(G), bf(p); cov = bf(G * p) - mI * mp; var = bf(G * G) - mI * mI
aa = cov / (var + a.eps); bb = mp - aa * mI
q = bf(aa) * G + bf(bb)
q = np.clip((q - a.pull) / max(1 - a.pull, 1e-6), 0, 1)
al = np.where(band, q, p).astype(np.float32)
al = np.where(band, cv2.GaussianBlur(al, (0, 0), a.feather), al)
if a.keep_old: al = A0.copy()
# draft-cut strips along the left/right frame border above the ridge (a vertical seam in the sky)
for xs in (slice(0, 30), slice(W - 30, W)):
    col = al[:, xs]; solid_r = np.where((col > 0.99).all(1))[0]
    if len(solid_r):
        r0 = int(solid_r.min()); col[:max(r0 - 10, 0)] = np.where(col[:max(r0 - 10, 0)] < 0.6, 0, col[:max(r0 - 10, 0)]); al[:, xs] = col
n, lab = cv2.connectedComponents((al > 0.05).astype(np.uint8), connectivity=8)
deep = cv2.erode(m, k) > 0; keep = np.zeros(n, bool); keep[np.unique(lab[deep])] = True; keep[0] = False
far = cv2.distanceTransform((al <= 0.5).astype(np.uint8), cv2.DIST_L2, 3)
main = np.zeros(n, bool); main[np.unique(lab[deep])] = True
near_main = cv2.dilate(np.isin(lab, np.where(main)[0]).astype(np.uint8), np.ones((81, 81), np.uint8)) > 0
drop = (~keep[lab]) & (lab > 0) & ~near_main                      # true specks: away from the ground by > 40 px
al = (al * (1 - cv2.GaussianBlur(drop.astype(np.float32), (0, 0), 1.5))).astype(np.float32)
al[drop] = 0
# holes inside the ground (not connected to the sky above) -> 1
n2, lab2 = cv2.connectedComponents((al < 0.95).astype(np.uint8), connectivity=4)
sky_ids = np.unique(lab2[0, :]); hole = (al < 0.95) & ~np.isin(lab2, sky_ids) & (cv2.erode(m, np.ones((5, 5), np.uint8)) > 0)
al = np.where(hole, np.maximum(al, A0), al).astype(np.float32)
r16 = lambda nm: rd(os.path.join(a.dlv, nm))[..., :3].astype(np.float32) / 65535
skyc = np.clip(rd(a.sky16)[..., :3].astype(np.float32) / 65535 + r16("图层2_彗星_尘埃尾_黑底_线性减淡_16bit.tif") + r16("图层3_彗星_离子尾_颜色分解_黑底_线性减淡_16bit.tif")
               + a.glow * r16("图层6_天光_取自相机原图_黑底_线性减淡_16bit.tif"), 0, 1)
gnd = D4
# ground colour where the old draft cut was partial but the ground is solid now: the draft "unmixed" colour there
# made flat yellow/orange flecks. Taken from the ground stack instead (display lookup fitted on deep ground),
# matched to the surrounding ground by a local per-channel gain.
solid = al >= 0.99
dist = cv2.distanceTransform(solid.astype(np.uint8), cv2.DIST_L2, 3)
fix = (A0 < 0.995) & solid & (dist > 3)
deepg = (cv2.erode((A0 > 0.999).astype(np.uint8), np.ones((41, 41), np.uint8)) > 0)
Dm = np.empty_like(D4)
for c in range(3):
    x = I[..., c][deepg][::7]; y = D4[..., c][deepg][::7]; qs = np.unique(np.percentile(x, np.linspace(0.5, 99.9, 120)))
    xm, ym = [], []
    for l0, h0 in zip(qs[:-1], qs[1:]):
        sel = (x >= l0) & (x < h0)
        if sel.sum() > 20: xm.append(0.5 * (l0 + h0)); ym.append(np.median(y[sel]))
    ym = np.maximum.accumulate(np.array(ym)); Dm[..., c] = np.interp(I[..., c], np.array(xm), ym)
wg = (solid & ~fix & (A0 > 0.995)).astype(np.float32)
num = np.dstack([cv2.GaussianBlur(D4[..., c] * wg, (0, 0), 15) for c in range(3)]); dn = np.dstack([cv2.GaussianBlur(Dm[..., c] * wg, (0, 0), 15) for c in range(3)])
gain = np.clip(num / np.maximum(dn, 1e-5), 0.5, 2.0)
dev = np.abs(D4 - np.clip(Dm * gain, 0, 1)).max(2)
fix = fix | (solid & (dist > 3) & (cv2.dilate((dev > 0.025).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & (cv2.GaussianBlur((dev > 0.025).astype(np.float32), (0, 0), 3) < 0.6))
wfix = cv2.GaussianBlur(fix.astype(np.float32), (0, 0), 1.5)[..., None]
gnd = (wfix * np.clip(Dm * gain, 0, 1) + (1 - wfix) * D4).astype(np.float32)
print(f"ground colour re-taken from the stack at {int(fix.sum())} px (old partial cut, solid now)")
if a.darker:
    soft = cv2.GaussianBlur(((al > 0.01) & (al < 0.99)).astype(np.float32), (0, 0), 1.0)[..., None]
    gnd = (soft * np.minimum(gnd, skyc) + (1 - soft) * gnd).astype(np.float32)
comp = al[..., None] * gnd + (1 - al[..., None]) * skyc
u16 = lambda x: (np.clip(x, 0, 1) * 65535 + .5).astype(np.uint16)
tifffile.imwrite(os.path.join(a.out, "ground_rgba_16bit.tif"), np.dstack([u16(gnd), u16(al)]), photometric="rgb", extrasamples=["unassalpha"], compression="zlib")
np.save(os.path.join(a.out, "alpha.npy"), al.astype(np.float16)); np.save(os.path.join(a.out, "review_L_alpha.npy"), al > 0.5)
cv2.imwrite(os.path.join(a.out, "review.jpg"), (comp * 255 + .5).astype(np.uint8)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
json.dump(vars(a), open(os.path.join(a.out, "params.json"), "w"), ensure_ascii=False, indent=1)
print(f"band px {int(band.sum())}; changed |d|>0.1: {int((np.abs(al - A0) > 0.1).sum())}; partial alpha in open sky (>{a.band}px out): {int(((al > 0.02) & ~(cv2.dilate(m, k) > 0)).sum())}; ground area old/new {float((A0 > 0.5).mean()):.4f}/{float((al > 0.5).mean()):.4f}")
