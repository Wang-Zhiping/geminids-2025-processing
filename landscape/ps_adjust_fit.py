# Reproduce the PS adjustment stack of the sky PSB in Python, from the delivered layers only.
# Stack (bottom->top): background, [curves 1, B/C 2, curves 2, B/C 1] = T2, meteors 2.5 (screen), glow 2.6 (linear dodge), [B/C 1 copy] = T3
# f = T3(T2(x)) is measured where there are no meteors; T3 is fitted on the meteor pixels (monotone, 10 knots).
import numpy as np, tifffile, glob, sys
from scipy.optimize import least_squares
M = "/Volumes/My Passport/meteor_work/"; O = M + "output/索尼广角_尼康Hα混合/"
rd = lambda p: tifffile.imread(glob.glob(p)[0])[..., :3].astype(np.float32) / 65535
bg = rd(O + "1.2_*16bit_PS版.tif"); m25 = rd(O + "2.5_*16bit_PS版.tif"); m26 = rd(O + "2.6_*16bit_PS版.tif")
mer = tifffile.imread(M + "work_finals/user_psb_merged_16bit.tif").astype(np.float32) / 65535
nom = (m25.max(2) == 0) & (m26.max(2) == 0)
N = 1024; xc = (np.arange(N) + 0.5) / N
def lut_of(x, y):
    i = np.clip((x * N).astype(int), 0, N - 1); c = np.bincount(i, minlength=N); s = np.bincount(i, weights=y, minlength=N)
    ok = c > 20; return np.interp(xc, xc[ok], s[ok] / c[ok])
fch = [lut_of(bg[..., c][nom], mer[..., c][nom]) for c in range(3)]
print("f per channel at 0.1/0.3/0.6:", [[round(float(np.interp(v, xc, f)), 4) for v in (0.1, 0.3, 0.6)] for f in fch])
f = lut_of(bg[nom].ravel(), mer[nom].ravel()); f = np.maximum.accumulate(f)
res = np.abs(np.interp(bg, xc, f) - mer)[nom]
print("no-meteor residual: mean %.5f  p99 %.5f  max %.4f" % (res.mean(), np.percentile(res, 99), res.max()))
# spatial uniformity (layer masks?): residual by 4x4 blocks
r2 = np.abs(np.interp(bg, xc, f) - mer).mean(2) * nom; H, W = r2.shape
print("block residual x1000:\n", np.round(1000 * np.array([[r2[i*H//4:(i+1)*H//4, j*W//4:(j+1)*W//4].mean() for j in range(4)] for i in range(4)]), 2))
# fit T3 on meteor pixels
mm = (m25.max(2) > 0.02) | (m26.max(2) > 0.02); idx = np.nonzero(mm.ravel())[0]
rng = np.random.default_rng(0); idx = rng.choice(idx, min(len(idx), 400000), replace=False)
B = bg.reshape(-1, 3)[idx]; A = m25.reshape(-1, 3)[idx]; G = m26.reshape(-1, 3)[idx]; Y = mer.reshape(-1, 3)[idx]
kn = np.linspace(0, 1, 11)
def T3_of(p): return np.concatenate([[0], np.cumsum(np.abs(p))]) / np.sum(np.abs(p))        # monotone 0..1
def model(p, B, A, G):
    t3 = T3_of(p); fine = np.interp(xc, kn, t3)                                               # T3 on fine grid
    u = np.interp(np.interp(B, xc, f), fine, xc)                                              # T2(bg) = T3^-1(f(bg))
    v = np.clip(1 - (1 - u) * (1 - A) + G, 0, 1)                                              # screen, then linear dodge
    return np.interp(v, kn, t3)
r = least_squares(lambda p: (model(p, B, A, G) - Y).ravel(), np.ones(10), loss="soft_l1", f_scale=0.02)
t3 = T3_of(r.x); e = np.abs(model(r.x, B, A, G) - Y)
print("T3 knots:", np.round(t3, 4)); print("meteor-pixel residual: mean %.4f  p95 %.4f" % (e.mean(), np.percentile(e, 95)))
np.savez(M + "output/大山合成_草稿/ps_adjust_fit.npz", xc=xc, f=f, kn=kn, t3=t3)
