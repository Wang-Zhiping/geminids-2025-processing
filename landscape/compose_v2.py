import os
# big-mountain composite, natural version:
#  - ground stretched with the same asinh curve as the sky, calibrated so the ground photo's own sky background lands on the
#    user's sky background -> the sky/ground brightness relation of the real photo is kept
#  - the skyline comes from the ground photo itself (crisp); above it, the ground photo's own (trail-free) sky fades into the
#    user's sky over a few hundred pixels -> no cut-out edge, natural brighter/starless horizon
import sys, json, numpy as np, cv2, tifffile
from scipy.ndimage import percentile_filter, median_filter
M = "/Volumes/My Passport/meteor_work/"; OUT = sys.argv[1]
SC, ANG = float(sys.argv[2]), float(sys.argv[3])
S = tifffile.imread(os.environ.get("SKYIN", M + "work_finals/user_psb_merged_16bit.tif")).astype(np.float32) / 65535; H0, W = S.shape[:2]
aA = cv2.imread(M + "landscape_layers/sony_A_ground_2251-0134_alpha16.png", cv2.IMREAD_UNCHANGED).astype(np.float32) / 65535
nodata = (cv2.dilate((aA > 0.3).astype(np.uint8), np.ones((31, 31))) > 0) if aA.shape[:2] == (H0, W) else np.zeros((H0, W), bool)   # other skies: no known hole

# ground, linear: plain mean (sRGB primaries) ; trail-free sigma-clipped stack (rows >= its top) colour-mapped onto it
mean = tifffile.imread(M + "output/索尼广角_尼康Hα混合/5_大山地景_第11段_平均值_原亮度_32bit完整版.tif").astype(np.float32)[:4688, :7040]
clip = np.nan_to_num(tifffile.imread(M + "landscape_layers/sony_seg11_ground_1902-1920_rgb_f32.tif").astype(np.float32))[:4688, :7040]
r0 = int(np.argmax(clip.mean((1, 2)) > 0)) + 20
A = clip[r0 + 1000::7, ::7].reshape(-1, 3); B = mean[r0 + 1000::7, ::7].reshape(-1, 3)
X = np.hstack([A, np.ones((len(A), 1), np.float32)]); Mfit, *_ = np.linalg.lstsq(X, B, rcond=None)
G = mean.copy(); G[r0:] = (np.concatenate([clip[r0:], np.ones(clip[r0:].shape[:2] + (1,), np.float32)], 2) @ Mfit)
G = G[:4680, :7032]; G = cv2.resize(G, (W, int(round(G.shape[0] * W / G.shape[1]))), interpolation=cv2.INTER_AREA); Hg = G.shape[0]

# stretch calibration
skyb = np.median(G[r0 + 50:r0 + 400, 1500:5500].reshape(-1, 3), 0)              # ground photo's own sky, trail-free part
lo = np.percentile(G[3200:4500].reshape(-1, 3), 0.5, axis=0)
ub = np.median(S[200:2500, 200:2000].reshape(-1, 3), 0)
k = 30.0; t = float(ub.mean())
span0 = k * float((skyb - lo).mean()) / np.sinh(t * np.arcsinh(k))
stretch = lambda x, span: np.arcsinh(k * np.clip((x - lo) / span, 0, None)) / np.arcsinh(k)

# skyline (rough) from texture, smoothed; used only to place the fade band, the real edge is the photo itself
L = np.log(np.clip(cv2.medianBlur(np.clip(G.mean(2) * 65535 * 20, 1, 65535).astype(np.uint16), 5).astype(np.float32), 1, None))
L = cv2.medianBlur(L, 5); tex = cv2.GaussianBlur(np.abs(L - cv2.GaussianBlur(L, (0, 0), 4)), (0, 0), 6)
thr = np.percentile(tex[r0 + 50:r0 + 400], 99.5) * 1.3
hit = (tex > thr).astype(np.float32); kk = 120; cs = np.vstack([np.zeros((1, W), np.float32), np.cumsum(hit, 0)])
below = (cs[np.minimum(np.arange(Hg) + kk, Hg)] - cs[np.arange(Hg)]) / kk
solid = (hit > 0) & (below > 0.35) & (np.arange(Hg)[:, None] > 0.36 * Hg)
ridge = np.array([np.argmax(solid[:, c]) if solid[:, c].any() else Hg for c in range(W)], np.float32)
ridge = np.minimum(ridge, percentile_filter(ridge, 15, size=301, mode="nearest") + 60)
ridge = median_filter(ridge, size=41, mode="nearest")
env = cv2.GaussianBlur(percentile_filter(ridge, 10, size=301, mode="nearest")[None], (0, 0), 40)[0]   # smooth upper envelope

# placement: given scale/angle, lowest shift that keeps Orion etc. free but leaves no hole between sky and ground
cols = np.arange(W)
Mr = cv2.getRotationMatrix2D((W / 2, Hg), ANG, SC)
pr = cv2.transform(np.stack([cols, env], 1).astype(np.float32)[None], Mr)[0]; envc = np.interp(cols, pr[:, 0], pr[:, 1])
big = cv2.GaussianBlur(cv2.medianBlur((S.mean(2) * 255).astype(np.uint8), 15).astype(np.float32), (0, 0), 40)
interest = np.clip(big - np.median(big), 0, None); interest /= interest.max()
red = np.clip(S[..., 0] - S[..., 1], 0, None); interest += 2 * cv2.GaussianBlur(red, (0, 0), 20) / max(red.max(), 1e-6)
best = None
for dy in range(0, 3001, 25):
    top = envc + dy - 350                                   # where the ground photo starts to replace the user's sky
    cov = np.arange(H0)[:, None] >= top[None, :]
    cost = (interest * cov).sum() + 0.4 * np.clip(top - (H0 - 50), 0, None).sum() * 50 + 0.3 * (nodata & ~cov).sum()
    if best is None or cost < best[0]: best = (cost, dy)
dy = best[1]; Mr[1, 2] += dy
c2 = cv2.transform(np.array([[[0, Hg], [W, Hg]]], np.float32), Mr)[0]; Hc = int(min(c2[:, 1].min(), dy + Hg * SC) - 5)
envc = envc + dy
print(f"scale {SC} angle {ANG} shift {dy} canvas {W}x{Hc}")
Gc = cv2.warpAffine(G, Mr, (W, Hc), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT)
Sc = np.zeros((Hc, W, 3), np.float32); n = min(H0, Hc); Sc[:n] = S[:n]
rows = np.arange(Hc)[:, None]
json.dump(dict(scale=SC, angle=ANG, dy=int(dy), canvas=[W, Hc], span0=span0), open(OUT + "_placement.json", "w"))
np.save(OUT + "_envc.npy", envc)
np.save(OUT + "_Gc.npy", Gc); np.save(OUT + "_lo_k.npy", np.r_[lo, k, span0])
tifffile.imwrite(OUT + "_sky_canvas_16bit.tif", (np.clip(Sc, 0, 1) * 65535 + .5).astype(np.uint16), photometric="rgb")

def compose(bright=1.0, band=350, fade=400):
    D = stretch(Gc, span0 / bright)
    a = np.clip((rows - (envc[None, :] - band - fade)) / fade, 0, 1); a = (a * a * (3 - 2 * a)).astype(np.float32)
    return Sc * (1 - a[..., None]) + D * a[..., None], D, a
from PIL import Image, ImageDraw, ImageFont
fnt = ImageFont.truetype("/System/Library/Fonts/PingFang.ttc", 34)
tmed = float(np.median(envc))
for keep in [0.6, 0.7]:
    Hk = int(tmed + keep * (Hc - tmed)); ims = []
    for b in [0.8, 1.0, 1.3]:
        for band, fade in [(250, 300), (400, 500)]:
            c, _, _ = compose(b, band, fade); c = c[:Hk]
            p = Image.fromarray((cv2.resize(np.clip(c, 0, 1), (900, int(900 * Hk / W)), interpolation=cv2.INTER_AREA) * 255).astype(np.uint8))
            ImageDraw.Draw(p).text((12, 8), f"地面亮度x{b}  过渡{'窄' if band < 300 else '宽'}  山留{int(keep*100)}%", font=fnt, fill=(255, 255, 0)); ims.append(p)
    tw, th = ims[0].size; sheet = Image.new("RGB", (2 * tw + 10, 3 * th + 20), "white")
    for i, p in enumerate(ims): sheet.paste(p, ((i % 2) * (tw + 10), (i // 2) * (th + 10)))
    sheet.save(OUT + f"_v2对比_山留{int(keep*100)}%.jpg", quality=88)
c, D, a = compose(1.0, 250, 300)
cv2.imwrite(OUT + "_v2_1.0窄_大图.jpg", (np.clip(c[:int(tmed + .6 * (Hc - tmed))], 0, 1) * 255).astype(np.uint8)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
