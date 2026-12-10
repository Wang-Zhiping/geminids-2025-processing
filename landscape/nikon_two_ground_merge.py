# two Nikon mountain stacks on one canvas (same lens, same frame position): FRONT stack on the left, BACK stack rising behind it on
# the right.  Not a real panorama (the two views point in different directions) - both are real mountains from the same spot.
# in: PFXF / PFXB (nikon_own_ground_prep.py + sky_segment_clean.py)   out: PFXO _Gc/_skyseg/_envc/_lo_k/_placement/_sky_canvas
import sys, json, shutil, numpy as np, cv2
from scipy.ndimage import percentile_filter
PF, PB, PO, XCUT, XB = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])   # front used left of XCUT, back right of XB
GF = np.load(PF + "_Gc.npy"); GB = np.load(PB + "_Gc.npy"); H, W = GF.shape[:2]; q = 4
sF = np.load(PF + "_skyseg.npy"); sB = np.load(PB + "_skyseg.npy"); xq = np.arange(sF.shape[1])[None, :] * q
mF = ~sF & (xq < XCUT); mB = ~sB & (xq >= XB)
n, lab = cv2.connectedComponents(mF.astype(np.uint8)); mF = lab == np.bincount(lab[mF]).argmax()       # the big slope only
from scipy import ndimage as ndi
mF[:, :10] = mF[:, 10:11]; mB[:, -10:] = mB[:, -11:-10]                                     # no sky sliver at the frame edges
mF = ndi.binary_erosion(mF, iterations=1, border_value=1)                                            # front stack's edge carries a rim of its own (bright) sky
# same exposure: back stack scaled so its bright snow equals the front's
lum = lambda G, m: np.percentile(cv2.resize(G.mean(2), (W // q, H // q), interpolation=cv2.INTER_AREA)[m[:H // q, :W // q]], 97)
kB = lum(GF, mF) / lum(GB, mB); print("back stack gain", round(float(kB), 3)); GB *= kB
up = lambda m: cv2.resize(m.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
aF = cv2.GaussianBlur(cv2.erode((up(mF) > 0.5).astype(np.uint8), np.ones((7, 7))).astype(np.float32), (0, 0), 1.5)[..., None]   # 3 px inside: no sky fringe
aB = (up(mB) > 0.5).astype(np.float32)[..., None]
ramp = np.clip((np.arange(W) - (XB - 300)) / 600, 0, 1)[None, :, None]                   # sky of the photo: front's on the left, back's on the right
G = GF * (1 - ramp) + GB * ramp                                                          # (only used for the brightness / colour calibration)
G = G * (1 - aB) + GB * aB
aF2 = cv2.GaussianBlur(cv2.erode((up(mF) > 0.5).astype(np.uint8), np.ones((17, 17))).astype(np.float32), (0, 0), 1.5)[..., None]
aF = np.where(cv2.dilate(aB[..., 0], np.ones((25, 25)))[..., None] > 0, aF2, aF)       # over the back mountain: further inside, no rim of the front photo's sky
G = G * (1 - aF) + GF * aF
sky = ~(mF | mB); np.save(PO + "_skyseg.npy", sky); np.save(PO + "_Gc.npy", G.astype(np.float32))
ridge = np.where(sky.all(0), sky.shape[0], np.argmax(~sky, 0)).astype(np.float32) * q
env = cv2.GaussianBlur(percentile_filter(ridge, 10, size=75, mode="nearest")[None], (0, 0), 10)[0]
np.save(PO + "_envc.npy", np.interp(np.arange(W), np.arange(len(env)) * q, env))
for e in ["_lo_k.npy", "_placement.json", "_sky_canvas_16bit.tif"]: shutil.copy(PF + e, PO + e)
v = np.clip(G[::6, ::6] / np.percentile(G, 99.7), 0, 1) ** 0.5
cv2.imwrite("/Volumes/My Passport/meteor_work/work_finals/临时目录备份_scratchpad/merge.jpg", (v[..., ::-1] * 255).astype(np.uint8))
