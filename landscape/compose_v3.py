import os
# v3 on top of v2 placement: atmospheric extinction toward the horizon (stars fade, smooth sky glow stays), ground photo's sky
# lifted to that glow (thin haze near the ridge), lamp-lit warm patches on the cliffs neutralised
import sys, json, numpy as np, cv2, tifffile
M = "/Volumes/My Passport/meteor_work/"; P = os.environ.get("PFX", M + "output/大山合成_草稿/v2"); OUT = sys.argv[1]
ext_max, haze, keep, bright = [float(v) for v in sys.argv[2:6]]
DIM = float(sys.argv[8]) if len(sys.argv) > 8 else 0.4
HG = float(sys.argv[13]) if len(sys.argv) > 13 else 0.0
HS = float(sys.argv[14]) if len(sys.argv) > 14 else 450.0      # e-folding height of the horizon glow, px
ES = float(sys.argv[15]) if len(sys.argv) > 15 else 750.0      # height over which the stars fade, px
GRADE = float(sys.argv[11]) if len(sys.argv) > 11 else 0; COOL = float(sys.argv[12]) if len(sys.argv) > 12 else 1.0
MID = float(sys.argv[9]) if len(sys.argv) > 9 else 0.10; SNOW = float(sys.argv[10]) if len(sys.argv) > 10 else 0
RAISE = int(sys.argv[6]) if len(sys.argv) > 6 else 0; CROPW = int(sys.argv[7]) if len(sys.argv) > 7 else None
pl = json.load(open(P + "_placement.json")); W, Hc = pl["canvas"]
Gc = np.load(P + "_Gc.npy"); envc = np.load(P + "_envc.npy")
if RAISE: Gc = np.concatenate([Gc[RAISE:], np.repeat(Gc[-1:], RAISE, 0)]); envc = envc - RAISE                     # mountains up
lo0, lo1, lo2, k, span0 = np.load(P + "_lo_k.npy"); lo = np.array([lo0, lo1, lo2], np.float32)
Sc = tifffile.imread(os.environ.get("SKYCANVAS", P + "_sky_canvas_16bit.tif")).astype(np.float32) / 65535
S0 = tifffile.imread(os.environ.get("SKYIN", M + "work_finals/user_psb_merged_16bit.tif")); H0 = S0.shape[0]; del S0
aA = cv2.imread(M + "landscape_layers/sony_A_ground_2251-0134_alpha16.png", cv2.IMREAD_UNCHANGED).astype(np.float32) / 65535
S0 = tifffile.imread(os.environ.get("SKYIN", M + "work_finals/user_psb_merged_16bit.tif")).astype(np.float32) / 65535; sl = S0.mean(2); del S0
nd0 = cv2.erode((sl < np.percentile(sl, 0.2) + 0.004).astype(np.uint8), np.ones((9, 9)))
_, lab = cv2.connectedComponents(nd0); corner = cv2.dilate(((lab == lab[H0 - 1, W - 1]) & (nd0 > 0)).astype(np.uint8), np.ones((41, 41)))   # truly black corner only
if nd0[0, W - 1]: corner |= cv2.dilate((lab == lab[0, W - 1]).astype(np.uint8), np.ones((41, 41)))                  # black wedge top right
if os.environ.get("DARKFIX"):   # dark foreground silhouette at the bottom of the sky frame -> treated as "no sky data"
    slb = cv2.GaussianBlur(sl, (0, 0), 25); ref = float(np.median(slb[H0 - 1300:H0 - 800]))
    dk = ((slb < 0.62 * ref) | (slb > 1.5 * ref)) & (np.arange(H0)[:, None] > H0 - 800)      # dark silhouette or lit foreground haze
    corner |= cv2.dilate(dk.astype(np.uint8), np.ones((81, 81))); print("dark silhouette px", int(dk.sum()))
valid = np.zeros((Hc, W), np.float32); n = min(H0, Hc); valid[:n] = (corner == 0)[:n]
rows = np.arange(Hc)[:, None]; sm = lambda t: t * t * (3 - 2 * t)

# smooth sky glow (stars removed), extrapolated below the sky's lower edge / into the black corner
q = 4; small = cv2.resize(Sc, (W // q, Hc // q), interpolation=cv2.INTER_AREA); vs = cv2.resize(valid, (W // q, Hc // q), interpolation=cv2.INTER_AREA)
ms = np.stack([cv2.medianBlur((np.clip(small[..., i], 0, 1) * 255).astype(np.uint8), 15) for i in range(3)], 2).astype(np.float32) / 255
ms = np.stack([np.minimum(ms[..., i], cv2.GaussianBlur(ms[..., i], (0, 0), 8)) for i in range(3)], 2)   # no bright-star bumps
num = cv2.GaussianBlur(ms * vs[..., None], (0, 0), 30); den = cv2.GaussianBlur(vs, (0, 0), 30)[..., None]
glow = cv2.resize(num / np.maximum(den, 1e-4), (W, Hc), interpolation=cv2.INTER_CUBIC)

# black corner / below the old frame: glow continued from above only, plus star texture borrowed from sky further left
colv = valid.copy()
for c in range(0, W, 8):                                     # per column: glow of the lowest valid sky, carried down
    v = np.nonzero(colv[:, c] > 0)[0]
    if len(v): glow[v[-1]:, c:c + 8] = np.median(glow[max(0, v[-1] - 120):v[-1] - 20, c:c + 8], 0) if v[-1] > 140 else glow[v[-1]:, c:c + 8]
glow[valid == 0] = cv2.GaussianBlur(glow, (0, 0), 40)[valid == 0]
hp = Sc - cv2.resize(cv2.resize(Sc, (W // q, Hc // q), interpolation=cv2.INTER_AREA), (W, Hc), interpolation=cv2.INTER_CUBIC)
shift = np.zeros_like(hp); dxs = 1800; shift[:, dxs:] = hp[:, :-dxs]                 # stars from 1800 px to the left
up = np.zeros_like(hp); dys = 1500; up[:-dys] = shift[dys:]; up = np.where(valid[..., None] > 0, up, 0)   # never empty: take from above too
star_fill = np.where((np.roll(valid, dxs, 1) > 0)[..., None], shift, 0)
if os.environ.get("STARFILL"):   # sky continued far below the old frame (deep valley): star texture from a band higher up, meteors removed
    mm = np.zeros((Hc, W), np.float32)
    for f in os.environ.get("METMASK", "").split(","):
        if f: t_ = tifffile.imread(f).max(2) > 0.02 * 65535; mm[:H0] = np.maximum(mm[:H0], t_[:Hc][:H0] if t_.shape[0] >= H0 else 0)
    mm = cv2.GaussianBlur(cv2.dilate(mm, np.ones((31, 31))), (0, 0), 6)
    hpc = hp * (1 - mm[..., None]) * valid[..., None]
    dys2 = Hc - H0 + 500; tex = np.roll(hpc, (dys2, 1800), axis=(0, 1)); tex[:dys2] = 0
    star_fill = np.where(rows[..., None] >= H0 - 500, tex, star_fill)
fill = glow + np.clip(star_fill, -0.05, None)
fv = (cv2.GaussianBlur(cv2.erode(valid, np.ones((281, 281))), (0, 0), 60) * valid)[..., None]   # reaches 0 before the frame edge: no dark line there     # wide soft edge, 0 inside the corner
Sc = Sc * fv + fill * (1 - fv)
valid = np.ones_like(valid)

# extinction: stars fade toward the horizon (0 well above, ext_max just above the ridge)
hor = cv2.GaussianBlur(envc[None].astype(np.float32), (0, 0), 500, borderType=cv2.BORDER_REPLICATE)[0]   # smooth "horizon" (not the jagged ridge)
e = (np.clip((rows - (hor[None, :] - 150 - ES)) / ES, 0, 1) ** 2.0) * ext_max              # slow start high up, strongest at the ridge
Sky = (Sc * valid[..., None] + glow * (1 - valid[..., None])) * (1 - e[..., None]) + glow * e[..., None]
bgl = float(np.percentile(glow[:H0 // 2].mean(2), 20))                                   # dark-sky level
Sky = bgl + (Sky - bgl) * (1 - DIM * e[..., None] / max(ext_max, 1e-3))                    # diffuse light dims too (extinction)

# ground: same asinh stretch as the sky. Calibrated so that the ground photo's own sky just above the ridge equals the
# user's sky glow there -> the mountain keeps the photo's brightness ratio to the sky right above it. 'bright' scales on top.
yy = np.clip((envc - 150).astype(int), 0, Hc - 1); xx = np.arange(W)
g_above = np.median(cv2.GaussianBlur(Gc, (0, 0), 25)[yy, xx].mean(1) - lo.mean())
t = float(np.median(glow[yy, xx].mean(1)))
span = k * g_above / np.sinh(t * np.arcsinh(k)) / bright
print("span auto", span, "(old", span0, ") horizon glow", t)
D = np.arcsinh(k * np.clip((Gc - lo) / span, 0, None)) / np.arcsinh(k)
# lamp-lit patches (floodlights on the cliffs, warm, a few hundred px wide): at quarter resolution, brighter than the
# 300-px surroundings and warmer than ordinary rock -> pulled down to the surroundings, rock colour of the surroundings
q2 = 4; Dq = cv2.resize(D, (W // q2, Hc // q2), interpolation=cv2.INTER_AREA); Lq = Dq.mean(2) + 1e-4
ls = cv2.GaussianBlur(Lq, (0, 0), 10); lb = cv2.GaussianBlur(Lq, (0, 0), 75)
wq_ = cv2.GaussianBlur((Dq[..., 0] - Dq[..., 2]) / Lq, (0, 0), 10)
rockw = np.median(wq_[(rows[::q2][:Hc // q2] > envc[None, ::q2][:, :W // q2] + 200)])
lampq = np.clip((ls / lb - 1.25) / 0.3, 0, 1) * np.clip((wq_ - rockw - 0.05) / 0.1, 0, 1)
lampq = cv2.GaussianBlur(lampq, (0, 0), 6)
fac = np.clip(lb / ls, 0.3, 1.0)
lamp = cv2.resize(lampq, (W, Hc), interpolation=cv2.INTER_CUBIC).clip(0, 1) * (rows > envc[None, :] + 100)
facf = cv2.resize(fac, (W, Hc), interpolation=cv2.INTER_CUBIC)
colq = cv2.GaussianBlur(Dq, (0, 0), 75); colq = colq / (colq.mean(2, keepdims=True) + 1e-4)
col = cv2.resize(colq, (W, Hc), interpolation=cv2.INTER_CUBIC)
Lg = D.mean(2, keepdims=True)
D = D * (1 - lamp[..., None]) + (Lg * facf[..., None]) * col * lamp[..., None]
print("lamp area %.2f%%" % (100 * (lamp > 0.5).mean()))

# sky / mountain segmentation of the ground photo (region growing from the sure-sky band, see sky_segment.py)
seg = np.load(P + "_skyseg.npy").astype(np.float32)
mt = 1 - cv2.resize(seg, (W, Hc), interpolation=cv2.INTER_LINEAR)                    # mountain alpha, ~4 px soft
EDGE = int(os.environ.get("EDGE", "9"))
mt = cv2.erode((mt > 0.5).astype(np.uint8), np.ones((EDGE, EDGE))).astype(np.float32)     # 4 px inside the skyline (EDGE=9)
mt = cv2.GaussianBlur(mt, (0, 0), 1.5)
# snow-mountain tone curve on the mountain: mid-tones -> MID, brightest snow -> SNOW (power curve on luminance)
if SNOW > 0:
    Lm = D.mean(2)[mt > 0.99]; m50, m997 = np.percentile(Lm, 50), np.percentile(Lm, 99.7)
    gam = np.log(SNOW / MID) / np.log(m997 / m50); Acf = SNOW / m997 ** gam
    Lc = np.clip(D.mean(2, keepdims=True), 1e-5, None); Lnew = Acf * Lc ** gam
    Lnew = np.where(Lnew > 0.8, 0.8 + 0.2 * np.tanh((Lnew - 0.8) / 0.2), Lnew)
    D = D * (Lnew / Lc)
    print(f"tone: mid {m50:.3f}->{MID}  snow {m997:.3f}->{SNOW}  gamma {gam:.2f}")

# aerial perspective: the farthest rock/snow right below the skyline a touch lighter/greyer (sky colour)
yy2 = np.clip((envc - 200).astype(int), 0, Hc - 1); hzc0 = np.median(glow[yy2, xx], 0)
ridge_row = np.argmax(mt > 0.5, 0).astype(np.float32); ridge_row = cv2.GaussianBlur(ridge_row[None], (0, 0), 30)[0]
dd = np.clip(rows - ridge_row[None, :], 0, None)
D = D + haze * hzc0[None, None, :] * np.exp(-dd / 300.0)[..., None]

if HG > 0:   # faint horizon glow (light pollution / airglow), colour of the ground photo's own sky above the ridge
    hzc = np.median(D[np.clip((envc - 200).astype(int), 0, Hc - 1), xx], 0)
    dd = np.clip(hor[None, :] + 200 - rows, 0, None)
    gl = 0.6 * np.exp(-dd / HS) + 0.4 * np.exp(-dd / (3 * HS))                           # long tail: fades slowly, no visible edge
    Sky = Sky + HG * hzc[None, None, :] * gl[..., None]
if os.environ.get("MONO"):   # diffuse sky light never gets darker toward the horizon (no dark band between the old frame's glow and the ridge)
    q8 = 8; Ls = cv2.resize(Sky.mean(2), (W // q8, Hc // q8), interpolation=cv2.INTER_AREA)
    Ls = cv2.GaussianBlur(cv2.medianBlur((np.clip(Ls, 0, 1) * 255).astype(np.uint8), 9).astype(np.float32) / 255, (0, 0), 20)
    r8 = np.arange(Hc // q8)[:, None]; top8 = (hor[::q8][:W // q8][None, :] - 1800) / q8
    run = np.maximum.accumulate(np.where(r8 >= top8, Ls, 0), axis=0)
    add = cv2.GaussianBlur(np.clip(np.where(r8 >= top8, run - Ls, 0), 0, None), (0, 0), 12)
    cs = np.median(glow[yy2, xx], 0); cs = cs / cs.mean()
    Sky = Sky + cv2.resize(add, (W, Hc), interpolation=cv2.INTER_CUBIC)[..., None] * cs[None, None, :]
a = mt
edge = ((a > 0.01) & (a < 0.99)).astype(np.float32)
edge = cv2.GaussianBlur(cv2.dilate(edge, np.ones((EDGE - 4, EDGE - 4))), (0, 0), 1)[..., None]
D = D * (1 - edge) + np.minimum(D, Sky) * edge                                         # defringe: no light rim
comp = Sky * (1 - a[..., None]) + D * a[..., None]
tmed = float(np.median(envc)); Hk = int(tmed + keep * (Hc - tmed))
comp = np.clip(comp[:Hk, :CROPW], 0, 1)
if GRADE > 0:   # reference-style grade: lift the shadows (screen-like), cool tint in shadows/mid-tones, highlights stay neutral
    comp = comp + GRADE * (1 - comp)
    tint = np.array([0.78, 1.0, 1.25], np.float32); tint = tint / tint.mean()
    w = np.clip(1 - comp.mean(2, keepdims=True), 0, 1) ** 1.5
    comp = np.clip(comp * (1 + (tint - 1) * w * COOL), 0, 1)
cv2.imwrite(OUT + ".jpg", (comp * 255 + .5).astype(np.uint8)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
np.save(OUT + "_lamp.npy", lamp[:Hk].astype(np.float16))
if os.environ.get("FINAL"):   # layers for the PSD / 16 / 32 bit deliverables
    np.save(OUT + "_L_sky0.npy", np.clip(Sc[:Hk, :CROPW], 0, 1).astype(np.float32)); np.save(OUT + "_L_sky.npy", np.clip(Sky[:Hk, :CROPW], 0, 1).astype(np.float32))
    np.save(OUT + "_L_ground.npy", np.clip(D[:Hk, :CROPW], 0, 1).astype(np.float32)); np.save(OUT + "_L_alpha.npy", a[:Hk, :CROPW].astype(np.float32))
    np.save(OUT + "_L_comp.npy", comp.astype(np.float32))
print("canvas", W, Hk)
