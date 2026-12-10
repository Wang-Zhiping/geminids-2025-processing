# Nikon view: the 77 meteors (45 from the PS layer + 32 added) cleaned one by one and put on the designed brightness curve
# (same as the Sony picture: peak -> T_LO + (1.25 - T_LO) * t ** T_POW), plus an even glow.
# usage: nikon_meteors_curve.py OUT_PREFIX        env TLO (0.08) TPOW (1.5) COLMIX (0.75; 0 = new meteors keep their own colour)
import json, os, sys, glob, numpy as np, cv2, tifffile
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "pipeline")); sys.path.insert(0, HERE)
from meteor_layer import remap3; from meteor_tidy import tidy, glow_even
M = "/Volumes/My Passport/meteor_work/"; W = M + "work_finals/"; P = W + "临时目录备份_scratchpad/"; D = M + "claude_sony/sky/meteors_A_ref2302/"
OUT = sys.argv[1]; T_LO = float(os.environ.get("TLO", "0.08")); T_POW = float(os.environ.get("TPOW", "1.5")); MIX = float(os.environ.get("COLMIX", "0.75"))
lin = tifffile.imread(W + "view2wide_meteors_nikon+sony_linear_f32.tif")                       # the 45, linear
L6 = tifffile.imread(glob.glob(M + "output/尼康_View2加宽_版本对比/6_*16bit_PS版.tif")[0])[..., :3].astype(np.float32) / 65535   # the 45 as in the PS layer (colour)
HV, WV = lin.shape[:2]; J = json.load(open(P + "nkdedup.json")); ex = J["existing"]
names = set(json.load(open(W + "nikon_view2_extra_meteors_names.json"))); sel = [L for L in J["keep"] if L["name"] in names]
mx = np.load(P + "nkmet_mx.npy"); my = np.load(P + "nkmet_my.npy"); F = np.load(P + "nkmet_fit.npz")
gain = np.array([1.43, 1.46, 1.80], np.float32); colm = np.array([1.0757688, 1.0675031, 0.8567281], np.float32)
def disp(x):                                                                                   # added meteors: linear piece -> look of the PS layer
    nd = np.empty_like(x)
    for c in range(3):
        xs, ys = F[f"x{c}"], F[f"y{c}"]; sl = (ys[-1] - ys[-4]) / (xs[-1] - xs[-4]); nd[..., c] = np.where(x[..., c] > xs[-1], ys[-1] + (x[..., c] - xs[-1]) * sl, np.interp(x[..., c], xs, ys))
    nd *= gain; return np.clip((1 - MIX) * nd + MIX * nd.mean(2, keepdims=True) * colm, 0, None)
# common brightness unit: the 45 exist as "linear file", the 32 as raw pieces; one factor s brings the file to piece units
g1 = L6[..., 1]; l1 = lin[..., 1]; m = (g1 > 0.05) & (g1 < 0.55) & (l1 > 0); best = None
for gg in (1.0, float(gain[1])):
    r = np.interp(g1[m] / gg, F["y1"], F["x1"]) / l1[m]; q = np.percentile(r, [25, 50, 75]); sp = (q[2] - q[0]) / q[1]
    print("unit factor (gain %.2f): median %.4f  relative IQR %.2f" % (gg, q[1], sp))
    if best is None or sp < best[1]: best = (float(q[1]), sp)
s = best[0]
pcs = []                                                                                       # (kind, y0, y1, x0, x1, luminance, colour source)
cov = np.zeros((HV, WV), bool); yy, xx = np.mgrid[0:HV, 0:WV].astype(np.float32)
for E in ex:                                                                                   # the 45: a band around each recorded trail line
    c = np.array(E["c"]); v = np.array(E["v"]); e = np.array([c + (E["t0"] - 40) * v, c + (E["t1"] + 40) * v])
    x0, x1 = int(max(e[:, 0].min() - 40, 0)), int(min(e[:, 0].max() + 40, WV)); y0, y1 = int(max(e[:, 1].min() - 40, 0)), int(min(e[:, 1].max() + 40, HV))
    if x1 - x0 < 5 or y1 - y0 < 5: continue
    dx = xx[y0:y1, x0:x1] - c[0]; dy = yy[y0:y1, x0:x1] - c[1]; al = dx * v[0] + dy * v[1]; pe = np.abs(dx * v[1] - dy * v[0])
    b = (np.clip((24 - pe) / 6, 0, 1) * np.clip((al - E["t0"] + 30) / 10, 0, 1) * np.clip((E["t1"] + 30 - al) / 10, 0, 1)).astype(np.float32)
    cov[y0:y1, x0:x1] |= b > 0.5; pcs.append(("old", y0, y1, x0, x1, lin[y0:y1, x0:x1].mean(2) * s * b, L6[y0:y1, x0:x1]))
rest = cv2.dilate(((L6.max(2) > 0.03) & ~cov).astype(np.uint8), np.ones((15, 15), np.uint8)); n, lab, st, _ = cv2.connectedComponentsWithStats(rest)
for i in range(1, n):                                                                          # anything of the 45 not on a recorded line
    x0, y0, w, h, a = st[i]
    if a < 400: continue
    b = (lab[y0:y0 + h, x0:x0 + w] == i).astype(np.float32); pcs.append(("rest", y0, y0 + h, x0, x0 + w, lin[y0:y0 + h, x0:x0 + w].mean(2) * s * b, L6[y0:y0 + h, x0:x0 + w]))
del lab, rest, xx, yy
for L in sel:                                                                                  # the 32 added ones, from their raw pieces
    p = D + L["dir"] + "/pieces/" + L["name"]; mj = json.load(open(p + ".json")); px, py = mj["bbox"][:2]; a, b, c, e = L["bbox"]
    x = np.clip(np.nan_to_num(remap3(np.ascontiguousarray(np.load(p + ".npy").astype(np.float32)), mx[a:b, c:e] - px, my[a:b, c:e] - py, cv2.INTER_LINEAR)), 0, None)
    pcs.append(("new", a, b, c, e, x.mean(2), disp(x)))
pk = [float(np.percentile(cv2.GaussianBlur(q[5], (0, 0), 1.5), 99.9)) for q in pcs]
lp = np.log(np.maximum([p for p, q in zip(pk, pcs) if q[0] != "rest"], 1e-9)); a5, a97 = np.percentile(lp, [5, 97])
T = lambda p: T_LO + (1.25 - T_LO) * float(np.clip((np.log(max(p, 1e-9)) - a5) / (a97 - a5), 0, 1.15)) ** T_POW
print("pieces: old %d rest %d new %d | peak ratio 97th/5th: %.1f" % tuple([sum(q[0] == k for q in pcs) for k in ("old", "rest", "new")] + [float(np.exp(a97 - a5))]))
body = np.zeros((HV, WV, 3), np.float32); gl = np.zeros_like(body); cnt = {"tidy": 0, "kept_plain": 0, "dropped": 0}
for q, p in zip(pcs, pk):
    k, y0, y1, x0, x1, L, cs = q
    if p <= 0: cnt["dropped"] += 1; continue
    Ln = L / p; t = T(p); x = tidy(Ln, cs)
    if x is None:
        if k == "rest": cnt["dropped"] += 1; continue                                         # stray fragment
        Lb = cv2.GaussianBlur(Ln, (0, 0), 1.0); so = np.clip((Lb - 0.05) / 0.10, 0, 1); col = cv2.GaussianBlur(cs, (0, 0), 3.0); col = col / np.maximum(col.mean(2, keepdims=True), 1e-6)
        x = (Ln * so)[..., None] * col; cnt["kept_plain"] += 1                                 # a reviewed meteor too short for the axis fit: kept, only thresholded
    else: cnt["tidy"] += 1
    x = x * t; body[y0:y1, x0:x1] = np.maximum(body[y0:y1, x0:x1], x); gl[y0:y1, x0:x1] = np.maximum(gl[y0:y1, x0:x1], np.clip(x, 0, 1) ** 2.2 * t)
print(cnt)
tifffile.imwrite(OUT + "_body_f32.tif", np.clip(body, 0, 1), photometric="rgb"); tifffile.imwrite(OUT + "_glow_f32.tif", glow_even(gl), photometric="rgb")
