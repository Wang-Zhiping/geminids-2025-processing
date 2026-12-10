# Nikon View2 sky (+ extra meteors) with the Nikon's own mountain stack (21:18-22:52): inputs for sky_segment.py / compose_v3.py
#   PFX_Gc.npy, PFX_envc.npy, PFX_lo_k.npy, PFX_placement.json, PFX_sky_canvas_16bit.tif
import sys, json, numpy as np, cv2, tifffile
from scipy.ndimage import percentile_filter
M = "/Volumes/My Passport/meteor_work/"; SKY, PFX, OFF = sys.argv[1], sys.argv[2], int(sys.argv[3])     # OFF: canvas row of the photo frame's top row
ST = sys.argv[4] if len(sys.argv) > 4 else "nikon_2118_2252"
S = tifffile.imread(SKY).astype(np.float32) / 65535; H0, W = S.shape[:2]
g = np.nan_to_num(tifffile.imread(M + f"landscape_layers/{ST}_rgb_f32.tif").astype(np.float32))
sk = np.load(M + f"landscape_layers/{ST}_skyline_rows.npy").astype(np.float32)
r0 = int(np.argmax(g.mean((1, 2)) > 0)) + 12; g = g[r0:]; sk = sk - r0
# black point and white balance: darkest rock -> 0, bright snow -> neutral (the modified camera's raw colour is purple)
below = np.arange(g.shape[0])[:, None] > sk[None, :] + 60
px = g[below][::23]; lo = np.percentile(px, 0.5, axis=0); L = (px - lo).mean(1)
snow = px[L > np.percentile(L, 97)] - lo; wb = snow.mean() / snow.mean(0); print("lo", lo, "wb", wb)
g = (np.clip(g - lo, 0, None) * wb).astype(np.float32)
s = W / g.shape[1]; DY = OFF + int(round(r0 * s)); G = cv2.resize(g, (W, int(round(g.shape[0] * s))), interpolation=cv2.INTER_LANCZOS4); Hg = G.shape[0]
sk = np.interp(np.arange(W) / s, np.arange(len(sk)), sk) * s
env = cv2.GaussianBlur(percentile_filter(sk, 10, size=301, mode="nearest")[None], (0, 0), 40)[0]
Hc = DY + Hg
Gc = np.zeros((Hc, W, 3), np.float32); Gc[DY:] = G
Gc[:DY] = cv2.GaussianBlur(G[:40], (0, 0), 12).mean(0)[None]            # above the photo: its top sky rows continued (never shown)
Sc = np.zeros((Hc, W, 3), np.float32); n = min(H0, Hc); Sc[:n] = S[:n]
envc = env + DY
skyb = np.median(G[40:300, 1500:5000].reshape(-1, 3), 0); k = 30.0; t = float(np.median(S[200:2500, 200:2000]))
span0 = k * float(skyb.mean()) / np.sinh(t * np.arcsinh(k))
json.dump(dict(scale=s, angle=0.0, dy=DY, canvas=[W, Hc], span0=span0), open(PFX + "_placement.json", "w"))
np.save(PFX + "_envc.npy", envc); np.save(PFX + "_Gc.npy", Gc); np.save(PFX + "_lo_k.npy", np.r_[0, 0, 0, k, span0])
tifffile.imwrite(PFX + "_sky_canvas_16bit.tif", (np.clip(Sc, 0, 1) * 65535 + .5).astype(np.uint16), photometric="rgb")
print("TOP", DY, "canvas", W, Hc, "ridge rows", envc.min(), envc.max(), "sky ends", H0)
