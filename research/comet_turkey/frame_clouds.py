"""Per-frame cloud / sky-structure measure from the star-aligned frames (background already removed):
large-scale structure left in the sky after the degree-2 fit, as % of the sky level. Clouds show as high values."""
import sys, glob, os, json, numpy as np, cv2
fdir, skym, out = sys.argv[1:4]
sky = cv2.imread(skym, 0) > 0
res = {}
for p in sorted(glob.glob(os.path.join(fdir, "*_star.npy"))):
    n = os.path.basename(p)[:-9]
    a = np.load(p, mmap_mode="r"); H, W = a.shape[:2]
    g = np.nan_to_num(np.asarray(a[::8, ::8, 1], np.float32))
    g = cv2.medianBlur(g, 5); g = cv2.GaussianBlur(g, (0, 0), 6)
    m = cv2.resize(sky.astype(np.uint8), (g.shape[1], g.shape[0])) > 0
    bg = np.load(os.path.join(fdir, n + "_bg16.npy"))[..., 1]; lvl = float(np.median(bg))
    v = g[m]; res[n] = dict(p95=float(np.percentile(v, 95) / lvl * 100), sd=float(np.std(v) / lvl * 100))
    print(f"{n}  structure sd {res[n]['sd']:.2f}%  p95 {res[n]['p95']:.2f}% of sky", flush=True)
json.dump(res, open(out, "w"), indent=1)
