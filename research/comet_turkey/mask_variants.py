#!/usr/bin/env python3
"""Three mask variants for the ground layer (erode + feather), with full composites and a 100 % comparison sheet.
A = as delivered; B = ridge and small trees eroded 1 px + feathered sigma 1, the lone tree untouched;
C = everywhere eroded 1 px + feathered sigma 1.5. Masks as 16-bit greyscale TIFFs (load as a layer mask in Photoshop)."""
import os, sys, numpy as np, cv2, tifffile
W_ = "/Volumes/My Passport 1/turkey2024/work"; D9 = "/Volumes/My Passport 1/turkey2024/交付/土耳其_50mm_v9"
OUT = "/Volumes/My Passport 1/turkey2024/交付/土耳其_50mm_v10_蒙版三选一"; SP = "/private/tmp/claude-501/s/943032248979/scratchpad"
if os.path.exists(OUT): sys.exit("exists; never overwrite")
os.makedirs(OUT)
gr = tifffile.imread(W_ + "/抠图_50mm/r10b/ground_rgba_16bit.tif").astype(np.float32) / 65535
gnd, al = gr[..., :3], np.ascontiguousarray(gr[..., 3]); H, W = al.shape
r16 = lambda p: tifffile.imread(p)[..., :3].astype(np.float32) / 65535
skyc = np.clip(r16(W_ + "/星空角落修正_50mm/图层1_星空_角落修正_树缝颗粒_16bit.tif") + r16(D9 + "/图层2_彗星_尘埃尾_黑底_线性减淡_16bit.tif")
               + r16(D9 + "/图层3_彗星_离子尾_颜色分解_黑底_线性减淡_16bit.tif") + 0.6 * r16(D9 + "/图层6_天光_取自相机原图_黑底_线性减淡_16bit.tif"), 0, 1)
ero = lambda x: cv2.erode(x, np.ones((3, 3), np.uint8))
tree = np.zeros((H, W), np.float32); tree[3100:5300, 1750:3350] = 1; tree = cv2.GaussianBlur(tree, (0, 0), 60)
eb = cv2.GaussianBlur(ero(al), (0, 0), 1.0)
V = {"A_原样": al,
     "B_脊线侵蚀1px羽化1px_孤树不动": (tree * al + (1 - tree) * eb).astype(np.float32),
     "C_整体侵蚀1px羽化1.5px": cv2.GaussianBlur(ero(al), (0, 0), 1.5)}
u16 = lambda x: (np.clip(x, 0, 1) * 65535 + .5).astype(np.uint16)
comps = {}
for k, m in V.items():
    m = np.where(cv2.GaussianBlur(al, (0, 0), 3) > 0.999, 1.0, m).astype(np.float32)   # deep ground stays solid
    c = m[..., None] * gnd + (1 - m[..., None]) * skyc; comps[k] = c
    tifffile.imwrite(f"{OUT}/蒙版_{k}_16bit.tif", u16(m), compression="zlib")
    cv2.imwrite(f"{OUT}/整体_{k}.jpg", (c * 255 + .5).astype(np.uint8)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(k, "mean |change| at the edge vs A:", float(np.abs(m - al)[(al > 0.02) & (al < 0.98)].mean()))
crops = [(3330, 1990, 260, 260), (3700, 2850, 260, 260), (4380, 560, 160, 260), (4140, 3650, 160, 260)]
rows = []
for (y, x, h, w) in crops:
    tiles = [cv2.resize((comps[k][y:y + h, x:x + w] * 255).astype(np.uint8)[..., ::-1], (w * 2, h * 2), interpolation=cv2.INTER_NEAREST) for k in V]
    rows.append(np.hstack([np.pad(t, ((0, 0), (0, 6), (0, 0)), constant_values=255) for t in tiles]))
wm = max(r.shape[1] for r in rows); sheet = np.vstack([np.pad(r, ((0, 6), (0, wm - r.shape[1]), (0, 0)), constant_values=255) for r in rows])
cv2.imwrite(f"{OUT}/对比_200%_左A_中B_右C.jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 92]); cv2.imwrite(SP + "/mask_cmp.jpg", sheet)
for k in V: os.system(f'sips -Z 2400 "{OUT}/整体_{k}.jpg" --out "{SP}/整体_{k}.jpg" >/dev/null')
