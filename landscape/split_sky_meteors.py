# Sky without meteors, in the look of the PS-merged sky: outside the meteor layers the merged picture itself,
# under the meteors the plain sky layer pushed through the PS adjustments (per-channel curve measured on meteor-free pixels).
# usage: split_sky_meteors.py BG MERGED OUT METEORLAYER [METEORLAYER...]
import sys, numpy as np, tifffile, cv2
rd = lambda p: tifffile.imread(p)[..., :3].astype(np.float32) / 65535
bg = rd(sys.argv[1]); mer = rd(sys.argv[2]); OUT = sys.argv[3]
met = np.zeros(bg.shape[:2], np.float32)
for f in sys.argv[4:]: met = np.maximum(met, rd(f).max(2))
nom = met == 0; print("meteor-free fraction", round(float(nom.mean()), 3))
N = 2048; xc = (np.arange(N) + 0.5) / N; pred = np.empty_like(bg)
for c in range(3):
    i = np.clip((bg[..., c][nom] * N).astype(int), 0, N - 1); n = np.bincount(i, minlength=N); s = np.bincount(i, weights=mer[..., c][nom], minlength=N)
    ok = n > 20; lut = np.maximum.accumulate(np.interp(xc, xc[ok], s[ok] / n[ok])); pred[..., c] = np.interp(bg[..., c], xc, lut)
w = nom.astype(np.float32); den = np.maximum(cv2.GaussianBlur(w, (0, 0), 25), 1e-3)
r = np.abs(pred - mer)[nom]; print("curve residual on meteor-free px: mean %.5f p99 %.5f" % (r.mean(), np.percentile(r[::37], 99)))
for c in range(3): pred[..., c] += cv2.GaussianBlur((mer[..., c] - pred[..., c]) * w, (0, 0), 25) / den      # local offset (masks, gradients in the PSB)
# inside the meteor zone the plain sky layer (through the curve) is used as it is, NOT min(pred, merged): the merged picture has
# a slightly darker band beside many trails, and the minimum kept it as a dark "sleeve" around every meteor.  Feathered edge.
zone = cv2.dilate((met > 0.004).astype(np.uint8), np.ones((7, 7), np.uint8)).astype(np.float32)
t = cv2.GaussianBlur(zone, (0, 0), 3)[..., None]
sky = mer * (1 - t) + pred * t
tifffile.imwrite(OUT, (np.clip(sky, 0, 1) * 65535 + .5).astype(np.uint16), photometric="rgb", compression="zlib")
d = mer - sky; print("meteor part: max %.3f, px>0.01: %d" % (d.max(), int((d.max(2) > 0.01).sum())))
