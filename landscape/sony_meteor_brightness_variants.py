# Sony view meteor layer with the meteors' own brightness ratios kept (no arcsinh compression), several strengths.
# usage: sony_meteor_brightness_variants.py stats | build OUT_DIR
import json, glob, sys, os, numpy as np, tifffile, cv2
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pipeline")); from meteor_layer import clean_piece
M = "/Volumes/My Passport/meteor_work/"; D = M + "claude_sony/sky/meteors_A_ref2302/"; W = M + "work_finals/"; X = "sony_A_2251-0134_ref2302_d4_ha_x2"
drop = set(json.load(open(D + "drop.json"))); k = 2.114
gS = np.array(json.load(open(M + "sky_layers/sony_A_2251-0134_v2_star_color.json"))["gains_rgb"], np.float32)
gN = np.array(json.load(open(M + "sky_layers/view2_0242-0404_extended_star_color.json"))["gains_rgb"], np.float32)
al = cv2.imread(M + "landscape_layers/sony_A_ground_2251-0134_alpha16.png", cv2.IMREAD_UNCHANGED).astype(np.float32) / 65535
dirs = ["sony", "nikon", "other_sony16", "other_sony16p7", "other_sony16p8", "other_nikon", "new_true"]
lj = json.load(open(W + X + "_LOOK_f32.json")); lo = np.array(lj["black_point_rgb"], np.float32); span = float(lj["span"])
def pieces(pre):
    out = []
    for d in dirs:
        for p in sorted(glob.glob(D + d + "/pieces/*.json")):
            m = json.load(open(p)); n = m["name"]
            if not m.get("ok") or n in drop or not n.startswith(pre): continue
            pc = clean_piece(np.load(p[:-5] + ".npy") * (gN * k if pre == "NKO" else gS))
            x0, y0, x1, y1 = m["bbox"]; xa, ya = max(x0, 0), max(y0, 0); xb, yb = min(x1, 7040), min(y1, 4688)
            if xa >= xb or ya >= yb: continue
            sub = pc[ya - y0:yb - y0, xa - x0:xb - x0]
            if float((sub.sum(2) * (1 - al[ya:yb, xa:xb])).sum() / (sub.sum() + 1e-9)) < 0.2: continue
            out.append((n, (ya, yb, xa, xb), sub, float(sub.max())))
    return out
S = pieces("WZP"); N = pieces("NKO"); best = {}
for n, _, _, b in N: best[n] = max(best.get(n, 0), b)
nk = set(sorted(best, key=best.get, reverse=True)[:60]); b115 = S + [p for p in N if p[0] in nk]
flux = {}; peak = {}
for n, _, sub, _ in b115:
    flux[n] = flux.get(n, 0) + float(sub.sum()); peak[n] = max(peak.get(n, 0), float(np.percentile(cv2.GaussianBlur(sub.mean(2), (0, 0), 1.5), 99.9)))
keep75 = set(sorted(flux, key=flux.get, reverse=True)[:75])
pk = np.array(sorted(peak.values())) / span
if sys.argv[1] == "stats":
    print("meteors", len(pk), "| peak/span percentiles 5,25,50,75,90,100:", np.round(np.percentile(pk, [5, 25, 50, 75, 90, 100]), 3))
    look = lambda x: np.arcsinh(x * 30) / np.arcsinh(30); print("same through current look:", np.round(look(np.percentile(pk, [5, 25, 50, 75, 90, 100])), 3)); sys.exit()
OUT = sys.argv[2]; os.makedirs(OUT, exist_ok=True); Hc, Wc = 5912, 6200
u16 = lambda x: (np.clip(x, 0, 1) * 65535 + .5).astype(np.uint16)
ref = float(np.percentile(pk, 90))                       # the 90th-percentile meteor reaches full white in the "linear" version
for tag, sel in ((("115颗", b115), ("75颗", [p for p in b115 if p[0] in keep75])) if not os.environ.get("ONLY_D") else ()):
    L = np.zeros((4688, 7040, 3), np.float32)
    for n, (ya, yb, xa, xb), sub, _ in sel: L[ya:yb, xa:xb] += sub
    x = L / span / ref; del L
    for name, d in (("A_线性_真实亮度比例", x), ("B_折中_gamma0.6", np.clip(x, 0, None) ** 0.6), ("C_轻压缩_gamma0.4", np.clip(x, 0, None) ** 0.4)):
        c = np.zeros((Hc, Wc, 3), np.float32); c[:4688] = np.clip(d[:, :Wc], 0, 1)
        f = os.path.join(OUT, f"流星_原始亮度_{name}_{tag}_黑底")
        tifffile.imwrite(f + "_16bit.tif", u16(c), photometric="rgb", compression="zlib")
        cv2.imwrite(f + "_预览.jpg", cv2.resize((c * 255).astype(np.uint8)[..., ::-1], (Wc // 3, Hc // 3), interpolation=cv2.INTER_AREA)); print(f)

# ---- "D": a designed curve on each meteor's own peak brightness -------------------------------------------------------------
# Every meteor is scaled as a whole (its own profile along the trail stays as recorded), so that its peak lands on
#   T(peak) = T_LO + (T_HI - T_LO) * t ** 0.8,   t = position of log(peak) between the 5th and 97th percentile of all meteors
# -> the order and the spread stay (about 4x instead of 30x), the faint ones stay visible, the brightest ones clip slightly and get
#    thicker. A soft glow grows with T squared, so bright meteors also look wider, as they do to the eye.
T_LO = float(os.environ.get("TLO", "0.30")); T_HI = 1.25; T_POW = float(os.environ.get("TPOW", "0.8")); DTAG = os.environ.get("DTAG", "D")   # lower TLO / higher TPOW: faint meteors fainter
lp = np.log(np.array(list(peak.values())) / span); a5, a97 = np.percentile(lp, [5, 97])
def target(p): return T_LO + (T_HI - T_LO) * float(np.clip((np.log(p / span) - a5) / (a97 - a5), 0, 1.15)) ** T_POW
print("D curve: peak/span -> display peak:", [(round(float(np.exp(v)), 2), round(target(float(np.exp(v)) * span), 2)) for v in np.percentile(lp, [5, 25, 50, 75, 90, 100])])
def tidy(x):
    """one meteor piece (peak = 1): thin core only, no colour fringes, no faint fuzzy ends; None if it is not a trail"""
    L = x.mean(2); Lb = cv2.GaussianBlur(L, (0, 0), 1.0); m = Lb > 0.12 * Lb.max()
    ys, xs = np.nonzero(m)
    if len(ys) < 30: return None
    wts = Lb[ys, xs]; c = np.array([np.average(xs, weights=wts), np.average(ys, weights=wts)])
    P = np.stack([xs - c[0], ys - c[1]], 1); ev, evec = np.linalg.eigh((P * wts[:, None]).T @ P / wts.sum()); v = evec[:, 1]
    along = P @ v; length = float(np.percentile(along, 99) - np.percentile(along, 1)); width = 2.355 * float(np.sqrt(max(ev[0], 1e-6)))
    if length < 45 or length < 6 * width: return None                                # blob / fragment, not a trail
    yy, xx = np.mgrid[0:L.shape[0], 0:L.shape[1]]; d = np.abs((xx - c[0]) * (-v[1]) + (yy - c[1]) * v[0])   # distance from the trail axis
    sig = float(np.clip(1.6 * np.sqrt(max(ev[0], 1e-6)), 1.6, 3.2))                   # core half-width; projected (blurry) trails are capped
    core = np.exp(-(d / (1.8 * sig)) ** 4)                                            # flat over the core, gone by ~2.5 sigma
    soft = np.clip((Lb - 0.05) / 0.10, 0, 1); soft = soft * soft * (3 - 2 * soft)     # below 5 % of the peak: nothing (noise, fuzz)
    col = cv2.GaussianBlur(x, (0, 0), 3.0); col = col / np.maximum(col.mean(2, keepdims=True), 1e-6)   # colour along the trail, no pixel-scale fringes
    col = 1 + (col - 1) * 0.8
    return np.clip(L * core * soft, 0, None)[..., None] * col
CLEAN = bool(os.environ.get("CLEAN")); ndrop = 0
for tag, sel in (("115颗", b115), ("75颗", [p for p in b115 if p[0] in keep75])):
    body = np.zeros((4688, 7040, 3), np.float32); gl = np.zeros_like(body)
    for n, (ya, yb, xa, xb), sub, _ in sel:
        T = target(peak[n])
        if CLEAN:
            x = tidy(np.clip(sub / peak[n], 0, None))
            if x is None: ndrop += 1; continue
            x = x * T
        else: x = np.clip(sub / peak[n], 0, None) ** 0.85 * T        # 0.85: the fading ends of the trail stay visible
        body[ya:yb, xa:xb] += x; gl[ya:yb, xa:xb] += np.clip(x, 0, 1) ** 2.2 * T
    if os.environ.get("GLOW") == "even":          # four radii with falling weights: one continuous, even fall-off instead of a bright rim + plateau
        g = sum(w_ * cv2.GaussianBlur(gl, (0, 0), s_) for w_, s_ in ((0.40, 2.0), (0.30, 5.0), (0.20, 12.0), (0.10, 28.0))); del gl
        g = np.clip(g * 1.6, 0, 1) ** (1 / 1.5) * 0.42
    else:
        g = 0.6 * cv2.GaussianBlur(gl, (0, 0), 3) + 0.4 * cv2.GaussianBlur(gl, (0, 0), 10); del gl
        g = np.clip(g * 1.3, 0, 1) ** (1 / 2.2) * 0.5
    for name, d in ((DTAG + "_设计曲线_流星本体", body), (DTAG + "_设计曲线_流星柔光", g)):
        c = np.zeros((Hc, Wc, 3), np.float32); c[:4688] = np.clip(d[:, :Wc], 0, 1)
        f = os.path.join(OUT, f"流星_原始亮度_{name}_{tag}_黑底")
        tifffile.imwrite(f + "_16bit.tif", u16(c), photometric="rgb", compression="zlib"); tifffile.imwrite(f + "_32bit.tif", c, photometric="rgb"); print(f)
print("pieces dropped as fragments (both sets):", ndrop)
