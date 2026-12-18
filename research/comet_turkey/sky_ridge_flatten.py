"""Flatten the large-scale background of the star layer in the zone above the ridge.

The star layer (display values, background already near zero) keeps a warm grey lobe on the right and a dark strip
directly above the ridge.  The background is estimated with the ground masked out (block median, then a small median at
coarse scale, so stars are rejected) and its difference from the open-sky level is removed, with a weight that goes from 0
high in the sky to 1 near the ridge.  Where the result has less grain than open sky, grain from open sky at the same rows
is added.

  python sky_ridge_flatten.py SKY16 GROUND_RGBA16 OUT_DIR NAME [--top 3000 --full 3400 --blk 4 --med 5]
"""
import argparse, os, numpy as np, cv2, tifffile
ap = argparse.ArgumentParser(); ap.add_argument("sky"); ap.add_argument("ground"); ap.add_argument("out"); ap.add_argument("name")
ap.add_argument("--top", type=int, default=3000); ap.add_argument("--full", type=int, default=3400)
ap.add_argument("--blk", type=int, default=4); ap.add_argument("--med", type=int, default=5)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
sky = tifffile.imread(a.sky)[..., :3].astype(np.float32) / 65535
al = tifffile.imread(a.ground)[..., 3].astype(np.float32) / 65535
H, W = al.shape; b = a.blk
gm = cv2.dilate((al > 0.004).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0

def background(x):
    h, w = H // b, W // b
    t = x[:h * b, :w * b].copy(); t[gm[:h * b, :w * b]] = np.nan
    t = t.reshape(h, b, w, b, 3).transpose(0, 2, 1, 3, 4).reshape(h, w, b * b, 3)
    with np.errstate(all="ignore"): c = np.nanmedian(t, 2)
    bad = np.isnan(c[..., 0])
    for _ in range(400):                       # fill the ground by growing the sky values downwards
        if not bad.any(): break
        k = np.ones((3, 3), np.float32); v = np.where(bad[..., None], 0, c)
        s = cv2.filter2D(v, -1, k, borderType=cv2.BORDER_REPLICATE); n = cv2.filter2D((~bad).astype(np.float32), -1, k, borderType=cv2.BORDER_REPLICATE)
        new = bad & (n > 0); c[new] = s[new] / n[new][:, None]; bad &= ~new
    c16 = np.clip(c * 65535, 0, 65535).astype(np.uint16)
    c = np.dstack([cv2.medianBlur(c16[..., i].copy(), a.med) for i in range(3)]).astype(np.float32) / 65535
    c = cv2.GaussianBlur(c, (0, 0), 1.2)
    return cv2.resize(c, (W, H), interpolation=cv2.INTER_CUBIC)

bg = background(sky)
ref = np.median(bg[a.top - 500:a.top, 300:3200].reshape(-1, 3), 0)       # open-sky level just above the corrected zone
wy = np.clip((np.arange(H) - a.top) / (a.full - a.top), 0, 1); wy = (wy * wy * (3 - 2 * wy)).astype(np.float32)[:, None, None]
# keep the smooth brightening towards the horizon: brightness trend along y fitted (degree 2) to the background away from
# the ridge (more than 130 px above it) and left of the warm lobe; colour of the trend = colour of the open sky
ridge0 = np.argmax(al > 0.5, axis=0); ys, vs = [], []
for x in range(200, 3300, 16):
    y1 = ridge0[x] - 130
    if y1 > a.top - 400: yy = np.arange(a.top - 400, y1, 8); ys.append(yy); vs.append(bg[yy, x].mean(1))
ys = np.concatenate(ys).astype(np.float64); vs = np.concatenate(vs).astype(np.float64); t = (ys - a.top) / 1000
co = np.polyfit(t, vs, 2)
for _ in range(3):
    r = vs - np.polyval(co, t); k = np.abs(r) < 2.5 * 1.4826 * np.median(np.abs(r)); co = np.polyfit(t[k], vs[k], 2)
tr = np.polyval(co, (np.arange(H) - a.top) / 1000); tr = np.maximum.accumulate(np.where(np.arange(H) >= a.top - 400, tr, tr[a.top - 400]))
target = (tr[:, None] * (ref / ref.mean())[None, :]).astype(np.float32)[:, None, :]
print("trend (x255) at y=3000,3400,3800,4200:", [round(float(tr[y] * 255), 1) for y in (3000, 3400, 3800, 4200)])
out = sky - wy * (bg - target)
# grain: local standard deviation of the star-free part, compared with open sky in the same rows
def grain(x):
    hp = x.mean(2) - cv2.GaussianBlur(x.mean(2), (0, 0), 2); hp = np.clip(hp, -0.02, 0.02)
    return np.sqrt(cv2.GaussianBlur(hp * hp, (0, 0), 12))
g = grain(out); gref = np.median(g[a.top - 500:a.top, 300:3200])
lack = np.sqrt(np.clip(gref ** 2 - g ** 2, 0, None)) * (wy[..., 0] > 0)
rng = np.random.default_rng(3); nz = cv2.GaussianBlur(rng.standard_normal((H, W, 3)).astype(np.float32), (0, 0), 0.6)
nz /= nz.std(); nz = 0.75 * nz.mean(2, keepdims=True) + 0.5 * nz                     # mostly luminance grain
out = np.clip(out + nz * (lack * 1.0)[..., None] * wy, 0, 1)
print("ref", np.round(ref * 255, 2), "grain ref", round(float(gref * 255), 2))
tifffile.imwrite(f"{a.out}/{a.name}_16bit.tif", (out * 65535 + 0.5).astype(np.uint16), photometric="rgb", compression="zlib")
dec = np.where(out <= 0.04045, out / 12.92, ((out + 0.055) / 1.055) ** 2.4).astype(np.float32)
tifffile.imwrite(f"{a.out}/{a.name}_32bit.tif", dec, photometric="rgb", compression="zlib")
# check: background profile above the ridge, before and after
ridge = np.argmax(al > 0.5, axis=0); bg2 = background(out); g2 = grain(out)
for nm, x0, x1 in (("左", 200, 1200), ("中右", 2900, 3500), ("右", 3600, 4350)):
    for h in (15, 40, 70, 110, 160, 250, 400, 600):
        idx = [(ridge[x] - h, x) for x in range(x0, x1, 8) if ridge[x] - h > 0]; yy, xx = np.array(idx).T
        print(f"{nm} h={h:4d} 前 {np.round(np.median(bg[yy, xx], 0) * 255, 1)} 后 {np.round(np.median(bg2[yy, xx], 0) * 255, 1)} 颗粒 {np.median(g[yy, xx]) * 255:.2f} -> {np.median(g2[yy, xx]) * 255:.2f}")
