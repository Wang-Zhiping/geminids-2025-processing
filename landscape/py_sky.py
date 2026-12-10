# Pure-Python version of the PS work on the sky: delivered layers -> finished sky (no Photoshop).
#   T2 (curves 1, brightness/contrast 2, curves 2, brightness/contrast 1) on the sky, meteors 2.5 as Screen,
#   glow 2.6 as Linear Dodge, T3 (brightness/contrast 1 copy) on everything.  Curves come from ps_adjust_fit.py.
import numpy as np, tifffile, glob, sys
M = "/Volumes/My Passport/meteor_work/"; O = M + "output/索尼广角_尼康Hα混合/"
z = np.load(M + "output/大山合成_草稿/ps_adjust_fit.npz"); xc, f, kn, t3 = z["xc"], z["f"], z["kn"], z["t3"]
rd = lambda p: tifffile.imread(glob.glob(p)[0])[..., :3].astype(np.float32) / 65535
bg = rd(O + "1.2_*16bit_PS版.tif"); fine = np.interp(xc, kn, t3)
u = np.interp(np.interp(bg, xc, f), fine, xc).astype(np.float32); del bg                    # T2(sky)
m = rd(O + "2.5_*16bit_PS版.tif"); u = 1 - (1 - u) * (1 - m); del m                          # screen
g = rd(O + "2.6_*16bit_PS版.tif"); u = np.clip(u + g, 0, 1); del g                           # linear dodge
out = np.interp(u, kn, t3).astype(np.float32)                                                # T3
tifffile.imwrite(M + "work_finals/py_sky_merged_16bit.tif", (out * 65535 + .5).astype(np.uint16), photometric="rgb")
ref = tifffile.imread(M + "work_finals/user_psb_merged_16bit.tif").astype(np.float32) / 65535
d = np.abs(out - ref); print("python sky vs PS merge: mean %.4f (%.1f/255)  p99 %.4f" % (d.mean(), d.mean() * 255, np.percentile(d[::7, ::7], 99)))
