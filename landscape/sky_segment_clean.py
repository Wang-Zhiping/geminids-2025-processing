# sky / mountain segmentation for a ground photo with a clean, smooth sky (no reliable skyline given):
# flood from the top through low-gradient pixels whose brightness follows a smooth 2-D sky model; the model is refitted on the
# grown sky so it follows the sky down into the valleys.  Writes PFX_skyseg.npy (quarter res) and a new PFX_envc.npy.
import os, sys, numpy as np, cv2
from scipy import ndimage as ndi
from scipy.ndimage import percentile_filter
P = os.environ["PFX"]; TOP = int(sys.argv[1])           # first canvas row that holds photo data
Gc = np.load(P + "_Gc.npy"); H, W = Gc.shape[:2]; q = 4
L = cv2.resize(Gc.mean(2), (W // q, H // q), interpolation=cv2.INTER_AREA); h, w = L.shape
lg = cv2.GaussianBlur(np.log(np.clip(L, 1e-4, None)).astype(np.float32), (0, 0), 1.2)
gm = np.hypot(cv2.Sobel(lg, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(lg, cv2.CV_32F, 0, 1, ksize=3))
t0 = TOP // q + 5; rows = np.repeat(np.arange(h)[:, None], w, 1); inphoto = rows >= t0
seedband = (rows >= t0) & (rows < t0 + 40)
thr = np.percentile(gm[seedband], 99) * 1.6
yy, xx = np.mgrid[0:h, 0:w]; X = (xx / w - .5).astype(np.float32); Y = ((yy - t0) / w).astype(np.float32)
def model(mask, deg=3):
    terms = [X ** i * Y ** j for i in range(deg + 1) for j in range(deg + 1 - i)]
    A = np.stack([t[mask][::7] for t in terms], 1).astype(np.float64); c, *_ = np.linalg.lstsq(A, lg[mask][::7].astype(np.float64), rcond=None)
    return sum(ci * t for ci, t in zip(c, terms)).astype(np.float32)
sky = seedband.copy()
prev = 0
for it, tol in enumerate([0.05, 0.06] + [0.07] * 40):
    if it > 3 and sky.sum() < prev * 1.003: break
    prev = sky.sum()
    mod = model(sky & inphoto)
    cand = (gm < thr) & (np.abs(lg - mod) < tol) & inphoto
    cand = ndi.binary_opening(cand, iterations=2) | seedband
    lab, n = ndi.label(cand); ids = set(np.unique(lab[seedband])) - {0}
    new = np.isin(lab, list(ids)); print(it, int(new.sum())); sky = new
# last pass: dark vignetted corners of the photo, where the smooth model is a little off -> wider tolerance, grown from the sky found
mod = model(sky & inphoto); cand = ndi.binary_opening((gm < thr) & (np.abs(lg - mod) < 0.16) & inphoto, iterations=3) | sky
lab, n = ndi.label(cand); sky = np.isin(lab, list(set(np.unique(lab[sky])) - {0}))
edgecol = (xx > 0.9 * w) | (xx < 0.03 * w)                    # outermost columns: gradient only (strong vignetting)
cand = ndi.binary_opening((gm < thr) & inphoto & edgecol, iterations=4) | sky
lab, n = ndi.label(cand); sky = np.isin(lab, list(set(np.unique(lab[sky])) - {0}))
sky = ndi.binary_closing(sky, iterations=3) | sky
# the grown sky stops 20-30 px short of the rock (edge gradient, opening): carry it up to the rock through pixels that still
# have the sky's brightness (no gradient test), at most 10 quarter-res px
for _ in range(3):                             # reference = brightness of the sky already found nearby (not the global model)
    sf = sky.astype(np.float32); loc = cv2.GaussianBlur(lg * sf, (0, 0), 8) / np.maximum(cv2.GaussianBlur(sf, (0, 0), 8), 1e-3)
    skyish = (np.abs(lg - loc) < 0.045) & inphoto & (cv2.GaussianBlur(sf, (0, 0), 8) > 0.05)
    sky = ndi.binary_dilation(sky, iterations=4, mask=skyish | sky)
sky = ~ndi.binary_fill_holes(~sky)            # stars etc.: no mountain specks inside the sky
sky = ndi.binary_fill_holes(sky | ~inphoto)   # no sky holes inside... (holes of the sky itself)
lab, n = ndi.label(~sky); sz = ndi.sum(~sky, lab, range(1, n + 1)); keepm = np.isin(lab, 1 + np.nonzero(sz > 0.02 * h * w)[0]); sky = ~keepm
np.save(P + "_skyseg.npy", sky)
ridge = np.argmax(~sky, 0).astype(np.float32) * q
env = cv2.GaussianBlur(percentile_filter(ridge, 10, size=75, mode="nearest")[None], (0, 0), 10)[0]
envc = np.interp(np.arange(W), np.arange(w) * q, env); np.save(P + "_envc.npy", envc)
v = np.clip(L / np.percentile(L, 99.5), 0, 1) ** 0.5; o = np.dstack([v, v, v]); o[sky ^ ndi.binary_erosion(sky)] = (0, 1, 0)
ee = (envc[::q][:w] / q).astype(int); o[np.clip(ee, 0, h - 1), np.arange(w)] = (1, 0, 0)
cv2.imwrite("/Volumes/My Passport/meteor_work/work_finals/临时目录备份_scratchpad/seg.jpg", (o[t0 - 5:] * 255).astype(np.uint8)[..., ::-1])
