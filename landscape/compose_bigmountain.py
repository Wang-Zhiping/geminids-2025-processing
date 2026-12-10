# artistic composite: user's finished sky (PSB merged image) on top, Sony segment-11 big-mountain mean stack below on an
# extended canvas. Ground placement (shift + small rotation) is searched: the mountains must cover the black corner of
# the sky, and otherwise hide as little of the Milky Way / Orion / Barnard's Loop as possible.
# Rough ground mask + wide gradient + horizon glow ("light pollution"); several brightness/glow variants for the user.
import sys, json, numpy as np, cv2, tifffile
from scipy.ndimage import median_filter
M = "/Volumes/My Passport/meteor_work/"; OUT = sys.argv[1]
dec = lambda v: np.where(v <= 0.04045, v / 12.92, ((np.clip(v, 0, None) + 0.055) / 1.055) ** 2.4).astype(np.float32)
enc = lambda v: np.where(v <= 0.0031308, v * 12.92, 1.055 * np.clip(v, 0, None) ** (1 / 2.4) - 0.055).astype(np.float32)

sky = tifffile.imread(M + "work_finals/user_psb_merged_16bit.tif").astype(np.float32) / 65535; H0, W = sky.shape[:2]
g = tifffile.imread(M + "output/索尼广角_尼康Hα混合/5_大山地景_第11段_平均值_原亮度_16bit_PS版.tif").astype(np.float32) / 65535
g = g[:4680, :7032]                                    # drop the black sensor border (active area 7040x4688, minus a safety strip)
g = cv2.resize(g, (W, int(round(g.shape[0] * W / g.shape[1]))), interpolation=cv2.INTER_AREA)
Hg = g.shape[0]

# rough skyline of the ground: texture (rock/snow detail) vs. the smooth twilight sky; star trails are thin, killed by a median
L = np.log(cv2.medianBlur(np.clip(g.mean(2) * 65535, 1, 65535).astype(np.uint16), 5).astype(np.float32))
L = cv2.medianBlur(L, 5)                                # thin star trails out
tex = cv2.GaussianBlur(np.abs(L - cv2.GaussianBlur(L, (0, 0), 4)), (0, 0), 6)
thr = np.percentile(tex[:Hg // 3], 99.5) * 1.3
hit = (tex > thr).astype(np.float32)
k = 120; cs = np.vstack([np.zeros((1, W), np.float32), np.cumsum(hit, 0)])
below = (cs[np.minimum(np.arange(Hg) + k, Hg)] - cs[np.arange(Hg)]) / k          # fraction of textured rows just below
solid = (hit > 0) & (below > 0.35) & (np.arange(Hg)[:, None] > 0.36 * Hg)                                                # ground = texture that keeps going down
ridge = np.array([np.argmax(solid[:, c]) if solid[:, c].any() else Hg for c in range(W)], np.float32)
from scipy.ndimage import percentile_filter
ridge = np.minimum(ridge, percentile_filter(ridge, 15, size=301, mode="nearest") + 60)   # points that fell into the rock -> back up
ridge = median_filter(ridge, size=41, mode="nearest"); ridge = cv2.GaussianBlur(ridge[None], (0, 0), 8)[0]
ridge = percentile_filter(ridge, 8, size=241, mode="nearest")           # upper envelope: rather a bit of the ground photo's own sky
ridge = cv2.GaussianBlur(ridge[None], (0, 0), 25)[0] - 40
np.save(OUT + "_ridge.npy", ridge)

# sky: black corner (no data) and "interesting" structure (Milky Way, nebulae: large-scale brightness above background)
s_lum = sky.mean(2); nd0 = cv2.erode((s_lum < np.percentile(s_lum, 0.2) + 0.004).astype(np.uint8), np.ones((9, 9)))
aA = cv2.imread(M + "landscape_layers/sony_A_ground_2251-0134_alpha16.png", cv2.IMREAD_UNCHANGED).astype(np.float32) / 65535
nodata = cv2.dilate((aA > 0.3).astype(np.uint8), np.ones((31, 31))) > 0           # the A-segment ground (black corner) of the sky
big = cv2.GaussianBlur(cv2.medianBlur((s_lum * 255).astype(np.uint8), 15).astype(np.float32), (0, 0), 40)
interest = np.clip(big - np.median(big), 0, None); red = np.clip(sky[..., 0] - sky[..., 1], 0, None)
interest = interest / interest.max() + 2 * cv2.GaussianBlur(red, (0, 0), 20) / max(red.max(), 1e-6)


# black corner of the sky: fill with the smooth sky background, extrapolated (normalized convolution); the horizon glow covers it
valid = (~nodata).astype(np.float32); sl = dec(sky)
bgm = np.stack([cv2.medianBlur((np.clip(enc(sl[..., i]), 0, 1) * 255).astype(np.uint8), 31) for i in range(3)], 2).astype(np.float32) / 255
bgm = dec(bgm)
num = cv2.GaussianBlur(bgm * valid[..., None], (0, 0), 150); den = cv2.GaussianBlur(valid, (0, 0), 150)[..., None]
fill = num / np.maximum(den, 1e-4)
skyf = sl * valid[..., None] + fill * (1 - valid[..., None])
cv2.imwrite(OUT + "_dbg_skyfill.jpg", (cv2.resize(np.clip(enc(skyf), 0, 1), (1400, 932)) * 255).astype(np.uint8)[..., ::-1])

# placement search: scale, small rotation, shift. Cost = Milky Way / nebulae hidden + empty sky between sky and ground
cols = np.arange(W); best = None
for sc in [1.0, 1.2, 1.4]:
    for ang in np.arange(-4, 4.5, 1.0):
        Mr = cv2.getRotationMatrix2D((W / 2, Hg), ang, sc)
        pr = cv2.transform(np.stack([cols, ridge], 1).astype(np.float32)[None], Mr)[0]
        rc = np.interp(cols, pr[:, 0], pr[:, 1])
        for dy in range(0, 3001, 50):
            top = rc + dy
            cov = np.arange(H0)[:, None] >= top[None, :]
            hidden = (interest * cov).sum()
            gap = np.clip(H0 - top, 0, None) * 0 + np.clip(top - H0, 0, None)        # rows below the sky edge with no ground yet
            cost = hidden + 0.4 * gap.sum() + 0.15 * (nodata & ~cov).sum()
            if best is None or cost < best[0]: best = (cost, sc, ang, dy)
_, sc, ang, dy = best; print("placement: scale %.1f rotate %.1f deg shift %d px" % (sc, ang, dy))
Mr = cv2.getRotationMatrix2D((W / 2, Hg), ang, sc); Mr[1, 2] += dy
corners = cv2.transform(np.array([[[0, Hg], [W, Hg]]], np.float32), Mr)[0]
Hc = int(min(corners[:, 1].min(), dy + Hg * sc) - 5)
gc = cv2.warpAffine(g, Mr, (W, Hc), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT)
pr = cv2.transform(np.stack([cols, ridge], 1).astype(np.float32)[None], Mr)[0]; top = np.interp(cols, pr[:, 0], pr[:, 1])
rows = np.arange(Hc)[:, None]
skyc = np.zeros((Hc, W, 3), np.float32); skyc[:min(H0, Hc)] = skyf[:min(H0, Hc)]
if Hc > H0: skyc[H0:] = skyf[H0 - 1][None]                                    # below the old frame: continue the bottom row
json.dump(dict(scale=sc, angle=float(ang), dy=int(dy), canvas=[W, Hc]), open(OUT + "_placement.json", "w"))
np.save(OUT + "_top.npy", top)
tifffile.imwrite(OUT + "_ground_placed_16bit.tif", (np.clip(gc, 0, 1) * 65535 + .5).astype(np.uint16), photometric="rgb")
tifffile.imwrite(OUT + "_sky_canvas_16bit.tif", (np.clip(enc(skyc), 0, 1) * 65535 + .5).astype(np.uint16), photometric="rgb")

gl = dec(gc); below = rows > top[None, :] + 150; gb_ = gl[below]
lum = gb_.mean(1); snow = gb_[lum > np.percentile(lum, 98)].mean(0); wb = snow.mean() / snow
hz = np.median(skyf[H0 - 700:H0 - 200][valid[H0 - 700:H0 - 200] > 0], 0) * 1.3   # horizon colour
tiles = []
for snow_level in [0.18, 0.25, 0.33]:                                          # display level of the bright snow
    gr = gl * wb * (dec(np.float32(snow_level)) / snow.mean())
    for glow in [0.0, 0.6, 1.2]:
        fw = 150
        a = cv2.GaussianBlur((rows >= top[None, :] + fw * 0.2).astype(np.float32), (0, 0), fw / 2.5)   # 2-D soft edge
        d = np.clip(top[None, :] - rows, 0, None)
        glo = (glow * hz[None, None, :] * np.exp(-d / 600.0)[..., None]).astype(np.float32)
        comp = enc((skyc + glo) * (1 - a[..., None]) + gr * a[..., None])
        tiles.append((comp, f"雪亮度{snow_level}  光污染{glow}"))
from PIL import Image, ImageDraw, ImageFont
fnt = ImageFont.truetype("/System/Library/Fonts/PingFang.ttc", 34)
tmed = float(np.median(top))
for keep in [0.6, 0.7]:                                   # keep only the upper part of the mountains (from the median skyline)
    Hk = int(tmed + keep * (Hc - tmed)); ims = []
    for c, lab in tiles:
        c = c[:Hk]
        p = Image.fromarray((cv2.resize(np.clip(c, 0, 1), (900, int(900 * Hk / W)), interpolation=cv2.INTER_AREA) * 255).astype(np.uint8))
        ImageDraw.Draw(p).text((12, 8), lab + f"  山留{int(keep*100)}%", font=fnt, fill=(255, 255, 0)); ims.append(p)
    tw, th = ims[0].size; sheet = Image.new("RGB", (3 * tw + 20, 3 * th + 20), "white")
    for i, p in enumerate(ims): sheet.paste(p, ((i % 3) * (tw + 10), (i // 3) * (th + 10)))
    sheet.save(OUT + f"_变体对比_山留{int(keep*100)}%.jpg", quality=88); print("keep", keep, "canvas", W, Hk)
np.save(OUT + "_tmed.npy", np.array([tmed, Hc]))
