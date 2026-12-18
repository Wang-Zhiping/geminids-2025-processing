#!/usr/bin/env python3
"""
Colour and brightness of a final picture against the camera's own rendering of the reference frame (embedded JPG).
Regions: high sky, sky near the horizon, ground, comet (head + inner tail). For each: mean sRGB level and the
colour ratios R/G, B/G, in our picture and in the camera picture. The camera picture is one frame, so it is noisier
and brighter in the sky glow; the point is to see whether colour and brightness of ground and comet are close.

Usage: compare_to_camera.py FINAL_16bit.tif REF.ARW WORK/TAG HEAD_HALF_X HEAD_HALF_Y [--rot ccw]
"""
import sys, json, numpy as np, cv2, tifffile, rawpy

fin, raw, wd, hx, hy = sys.argv[1:6]
F = tifffile.imread(fin).astype(np.float32) / 65535                      # upright (rotated ccw from the sensor)
with rawpy.imread(raw) as r:
    J = cv2.imdecode(np.frombuffer(r.extract_thumb().data, np.uint8), cv2.IMREAD_COLOR)[..., ::-1].astype(np.float32) / 255
if (J.shape[0] > J.shape[1]) != (F.shape[0] > F.shape[1]):
    J = np.ascontiguousarray(np.rot90(J, 1))
J = cv2.resize(J, (F.shape[1], F.shape[0]), interpolation=cv2.INTER_AREA)
sky = cv2.imread(f"{wd}/skymask_ref_half.png", 0) > 0
sky = np.rot90(cv2.resize(sky.astype(np.uint8), (F.shape[0], F.shape[1])) > 0, 1)
H, W = F.shape[:2]
cx_s, cy_s = 2 * float(hx) + .5, 2 * float(hy) + .5                     # sensor full px -> upright: (x_u, y_u) = (y_s, W_s-1-x_s)
cxu, cyu = cy_s, (F.shape[0] - 1) - cx_s
yy, xx = np.mgrid[0:H, 0:W]
first_sky_row = np.where(sky.any(0), np.argmax(sky[::-1], axis=0), 0)   # rows counted from the bottom
hz = H - first_sky_row                                                    # horizon row per column (upright)
reg = {
    "高空": sky & (yy < 0.3 * H),
    "地平线附近天空": sky & (yy > hz[None, :] - 400) & (yy < hz[None, :] - 60),
    "地面": (yy > hz[None, :] + 200),
    "彗头+内尾": (np.hypot(xx - cxu, yy - cyu) < 250),
}
out = {}
for k, m in reg.items():
    a = np.median(F[m], 0); b = np.median(J[m], 0)
    out[k] = dict(ours=a.round(4).tolist(), camera=b.round(4).tolist())
    print(f"{k:8s} 我们 亮度 {a.mean():.3f} R/G {a[0] / a[1]:.2f} B/G {a[2] / a[1]:.2f}   |  相机原图 亮度 {b.mean():.3f} R/G {b[0] / b[1]:.2f} B/G {b[2] / b[1]:.2f}")
json.dump(out, open(fin.rsplit("/", 1)[0] + "/和原图对比.json", "w"), ensure_ascii=False, indent=1)
side = np.concatenate([cv2.resize(J, (W // 4, H // 4)), cv2.resize(F, (W // 4, H // 4))], 1)
cv2.imwrite(fin.rsplit("/", 1)[0] + "/和原图对比_左相机右我们.jpg", (np.clip(side, 0, 1) * 255).astype(np.uint8)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
