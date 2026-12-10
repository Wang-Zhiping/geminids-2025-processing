import sys, numpy as np, cv2, tifffile
o = sys.argv[1]; S = "/data/meteor_work/scratch"
U = tifffile.imread(o + "_uncut_16bit.tif").astype(np.float32) / 65535
A = cv2.imread(o + "_16bit.png", -1)[..., 3].astype(np.float32) / 65535
H, W = A.shape; Lum = U.mean(2)
tex = cv2.GaussianBlur(np.abs(Lum - cv2.GaussianBlur(Lum, (0, 0), 1.5)), (0, 0), 3)
sky0 = A < 0.05
t = np.percentile(tex[sky0], 99) * 1.3
textured = tex > t
# skyline per column: first row (at/below the old skyline's top region) where texture persists for 12 px
old_top = np.argmax(A > 0.5, 0)
run = cv2.erode(textured.astype(np.uint8), np.ones((12, 1)), anchor=(0, 0)) > 0   # textured for the next 12 rows
line = np.empty(W, int)
for x in range(W):
    c = np.nonzero(run[old_top[x]:, x])[0]
    line[x] = old_top[x] + (c[0] if len(c) else 0)
# never below the old skyline by more than the grey blocks can be (limit 600 px) and smooth small spikes
line = np.minimum(line, old_top + 600)
from scipy.ndimage import median_filter, grey_opening
# remove narrow upward spikes (grey sky columns) but keep real peaks: opening of the ground height then a median
hgt = H - line
hgt = grey_opening(hgt, size=31)
line = (H - median_filter(hgt, size=15)).astype(int)
ys = np.arange(H)[:, None]
g = (ys >= line[None]).astype(np.float32)
g = cv2.erode(g, np.ones((5, 5)))                      # 1-2 px inside the ridge: no light halo on a dark sky
try:
    alpha = cv2.ximgproc.guidedFilter(Lum, g, 3, 1e-3)
except AttributeError:
    alpha = cv2.GaussianBlur(g, (0, 0), 1.0)
alpha = np.clip(alpha, 0, 1) * (ys >= line[None] - 6)
np.save(S + "/big_alpha_refined.npy", alpha.astype(np.float32))
print("ground before %.2f%%  after %.2f%%; skyline moved down median %d px, max %d px" %
      (100 * (A > 0.5).mean(), 100 * (alpha > 0.5).mean(), np.median(line - old_top), (line - old_top).max()))
bg = np.zeros_like(U); bg[:] = (0.03, 0.03, 0.08)
comp = U * alpha[..., None] + bg * (1 - alpha[..., None])
cv2.imwrite(S + "/big_ov4.jpg", (cv2.resize(comp, (1800, 1202), interpolation=cv2.INTER_AREA)[..., ::-1] * 255).astype(np.uint8))
crops = []
for x in [400, 1600, 2800, 4000, 5200, 5700]:
    y = int(line[x]); c = (comp[max(0, y - 250):y + 250, x - 300:x + 300][..., ::-1] * 255).astype(np.uint8)
    crops.append(cv2.copyMakeBorder(c, 0, 500 - c.shape[0], 0, 600 - c.shape[1], cv2.BORDER_CONSTANT))
cv2.imwrite(S + "/big_edges4.jpg", np.vstack([np.hstack(crops[:3]), np.hstack(crops[3:])]), [cv2.IMWRITE_JPEG_QUALITY, 90])
