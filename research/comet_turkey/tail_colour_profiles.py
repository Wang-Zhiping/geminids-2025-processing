"""Cross-tail profiles per colour channel in the comet-aligned stack: does the blue light sit on the antisolar line
(ion tail) while red/green sit on the dust tail?  usage: STACK BG16 HX HY ADX ADY ARCSEC_PER_FULL_PX OUT_PNG"""
import sys, numpy as np, cv2, tifffile
STK, BG16, HX, HY, ADX, ADY, SC, OUT = sys.argv[1:9]
img = tifffile.imread(STK).astype(np.float32); H, W = img.shape[:2]
bg = cv2.resize(np.load(BG16), (W, H), interpolation=cv2.INTER_CUBIC)
x = np.nan_to_num(img - bg); s = 2
x = cv2.resize(x, (W // s, H // s), interpolation=cv2.INTER_AREA)
x = np.dstack([cv2.medianBlur(np.ascontiguousarray(x[..., c]), 5) for c in range(3)])      # stars out (roughly)
hx, hy = (2 * float(HX) + .5) / s, (2 * float(HY) + .5) / s
a = np.array([float(ADX), float(ADY)]); a /= np.linalg.norm(a); nr = np.array([-a[1], a[0]])
pxdeg = 3600 / float(SC) / s
acr = np.linspace(-0.6, 0.6, 241)
dists = (0.5, 1, 1.5, 2, 3, 4)
for d in dists:
    prof = []
    for t in np.linspace(d - 0.15, d + 0.15, 13):
        P = np.array([hx, hy]) + a * t * pxdeg + acr[:, None] * nr * pxdeg
        mx, my = P[:, 0].astype(np.float32), P[:, 1].astype(np.float32)
        prof.append(np.stack([cv2.remap(np.ascontiguousarray(x[..., c]), mx.reshape(1, -1), my.reshape(1, -1), cv2.INTER_LINEAR)[0] for c in range(3)], 1))
    p = np.mean(prof, 0); p -= np.median(np.r_[p[:30], p[-30:]], 0)      # local background from the profile ends
    cen = []
    for c, col in enumerate('rgb'):
        q = p[:, c]; m = q > 0.3 * q.max()
        cen.append(float((acr[m] * q[m]).sum() / q[m].sum()))
    pk = [float(acr[np.argmax(np.convolve(p[:, c], np.ones(7) / 7, "same"))]) for c in range(3)]
    print(f"{d:4.1f} deg: peak R {pk[0]:+.3f} G {pk[1]:+.3f} B {pk[2]:+.3f}; centroid R {cen[0]:+.3f}  G {cen[1]:+.3f}  B {cen[2]:+.3f} deg across;  peak B/G {p[:, 2].max() / p[:, 1].max():.2f}")
