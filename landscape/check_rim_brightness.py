# find light rims along the skyline: thin band just inside the mountain edge brighter than both the sky outside and the mountain deeper in
import sys, numpy as np, cv2
IN, OUT = sys.argv[1], sys.argv[2]
im = cv2.imread(IN + ".jpg"); L = im.astype(np.float32).mean(2); a = (np.load(IN + "_L_alpha.npy") > 0.5).astype(np.uint8); H, W = a.shape
d_in = cv2.distanceTransform(a, cv2.DIST_L2, 3); d_out = cv2.distanceTransform(1 - a, cv2.DIST_L2, 3)
Lb = cv2.GaussianBlur(L, (0, 0), 1.2); res = []
for x0 in range(0, W - 60, 60):
    sl = np.s_[:, x0:x0 + 60]
    rim = Lb[sl][(d_in[sl] > 0) & (d_in[sl] <= 5)]; deep = Lb[sl][(d_in[sl] > 14) & (d_in[sl] <= 40)]; sky = Lb[sl][(d_out[sl] > 3) & (d_out[sl] <= 25)]
    if len(rim) < 30 or len(deep) < 30 or len(sky) < 30: continue
    r, dp, s = np.percentile(rim, 75), np.percentile(deep, 75), np.median(sky)
    ys = np.nonzero(a[:, x0 + 30])[0]; res.append((r - max(dp, s), x0, int(ys[0]) if len(ys) else 0, r, dp, s))
res.sort(reverse=True); print("worst rims (excess, x, y, rim, deep, sky):"); [print("  %.1f x%d y%d  rim %.0f deep %.0f sky %.0f" % t) for t in res[:10]]
tiles = []
for e, x, y, *_ in res[:6]:
    x1 = int(np.clip(x - 60, 0, W - 180)); y1 = int(np.clip(y - 60, 0, H - 120))
    t = cv2.resize(im[y1:y1 + 120, x1:x1 + 180], None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC); cv2.putText(t, f"x{x} y{y} +{e:.0f}", (8, 24), 0, 0.7, (0, 255, 255), 2); tiles.append(t)
cv2.imwrite(OUT, np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:6])]))
