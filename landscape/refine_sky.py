import sys, numpy as np, cv2, tifffile
o = sys.argv[1]; S = "/data/meteor_work/scratch"
U = tifffile.imread(o + "_uncut_16bit.tif").astype(np.float32) / 65535        # LOOK, whole frame
A = cv2.imread(o + "_16bit.png", -1)[..., 3].astype(np.float32) / 65535
H, W = A.shape
Lum = U.mean(2)
tex = cv2.GaussianBlur(np.abs(Lum - cv2.GaussianBlur(Lum, (0, 0), 1.5)), (0, 0), 4)   # local texture
sky0 = A < 0.05
# sky colour model per column band from the sure-sky rows just above the skyline
rows = np.where(sky0.any(0), H - np.argmax(sky0[::-1], 0), 0)
ref = np.zeros((W, 3), np.float32)
for x in range(W):
    y1 = int(np.argmax(~sky0[:, x])) if (~sky0[:, x]).any() else H
    ref[x] = np.median(U[max(0, y1 - 120):max(1, y1 - 20), x], 0) if y1 > 30 else U[0, x]
ref = cv2.GaussianBlur(ref[None], (0, 0), 60)[0]
dc = np.linalg.norm(U - ref[None], axis=2)
t_tex = np.percentile(tex[sky0], 99); print("sky texture p99 %.4f, colour dist p99 %.4f" % (t_tex, np.percentile(dc[sky0], 99)))
cand = (tex < t_tex * 1.2) & (dc < max(0.05, np.percentile(dc[sky0], 99) * 1.5))
cand = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5))) > 0
# keep only candidates connected to the sure sky
lab_in = (cand | sky0).astype(np.uint8)
n, lab = cv2.connectedComponents(lab_in, connectivity=4)
keep = np.unique(lab[sky0]); sky = np.isin(lab, keep[keep > 0])
sky = cv2.morphologyEx(sky.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7))) > 0
ground = ~sky
ground = cv2.morphologyEx(ground.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5))) > 0
# soft edge: guided by luminance
alpha = ground.astype(np.float32)
try:
    alpha = cv2.ximgproc.guidedFilter(Lum, alpha, 4, 1e-3)
except AttributeError:
    alpha = cv2.GaussianBlur(alpha, (0, 0), 1.2)
alpha = np.clip(alpha, 0, 1)
print("ground before %.2f%%  after %.2f%%" % (100 * (A > 0.5).mean(), 100 * (alpha > 0.5).mean()))
np.save(S + "/big_alpha_refined.npy", alpha.astype(np.float32))
bg = np.zeros_like(U); bg[:] = (0.08, 0.08, 0.25)
comp = U * alpha[..., None] + bg * (1 - alpha[..., None])
cv2.imwrite(S + "/big_ov2.jpg", (cv2.resize(comp, (1800, 1202), interpolation=cv2.INTER_AREA)[..., ::-1] * 255).astype(np.uint8))
r = np.array([np.argmax(alpha[:, x] > 0.5) for x in range(W)]); crops = []
for x in [400, 1600, 2800, 4000, 5200, 5700]:
    y = int(r[x]); c = (comp[max(0, y - 250):y + 250, x - 300:x + 300][..., ::-1] * 255).astype(np.uint8)
    crops.append(cv2.copyMakeBorder(c, 0, 500 - c.shape[0], 0, 600 - c.shape[1], cv2.BORDER_CONSTANT))
cv2.imwrite(S + "/big_edges2.jpg", np.vstack([np.hstack(crops[:3]), np.hstack(crops[3:])]), [cv2.IMWRITE_JPEG_QUALITY, 90])
