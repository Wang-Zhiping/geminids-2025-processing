# soft glow layer for a meteor layer: blurred copy (two radii) of the meteor light, as its own layer (Linear Dodge in PS)
import sys, numpy as np, cv2, tifffile
from PIL import ImageCms
src, sky, out = sys.argv[1], sys.argv[2], sys.argv[3]      # meteor 16bit layer, sky 16bit, output prefix
m = tifffile.imread(src).astype(np.float32) / 65535
lin = m ** 2.2                                              # blur in (approx.) linear light, so it spreads like real glare
g = 0.7 * cv2.GaussianBlur(lin, (0, 0), 3) + 0.3 * cv2.GaussianBlur(lin, (0, 0), 9)
g = np.clip(g * 1.3, 0, 1) ** (1 / 2.2) * 0.45      # soft halo; tune with layer opacity in PS
icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
tifffile.imwrite(out + "_16bit_PS版.tif", (np.clip(g, 0, 1) * 65535 + .5).astype(np.uint16), photometric="rgb", extratags=[(34675, "B", len(icc), icc, True)])
s = tifffile.imread(sky)[..., :3].astype(np.float32) / 65535
a = np.clip(s + m, 0, 1); b = np.clip(s + m + g, 0, 1)
y0, y1, x0, x1 = map(int, sys.argv[4].split(",")) if len(sys.argv) > 4 else (0, s.shape[0], 0, s.shape[1])
cmp = np.hstack([a[y0:y1, x0:x1], b[y0:y1, x0:x1]])
cv2.imwrite(out + "_对比_无柔光vs有柔光.jpg", (cv2.resize(cmp, (2400, int(2400 * cmp.shape[0] / cmp.shape[1])), interpolation=cv2.INTER_AREA)[..., ::-1] * 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 90])
