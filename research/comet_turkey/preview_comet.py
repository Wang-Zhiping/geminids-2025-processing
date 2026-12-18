#!/usr/bin/env python3
"""Check images of a comet stack (display stretch only; the linear TIFF is untouched).
  1. whole frame, upright, background-subtracted, asinh stretch
  2. 100 % crop around the nucleus
  3. single frame vs stack, same crop, same stretch
Usage: preview_comet.py STACK.tif SINGLE_star.npy BG16.npy COMET_HALF_X COMET_HALF_Y OUT_PREFIX [--title T]"""
import argparse, numpy as np, cv2, tifffile
from PIL import Image, ImageDraw, ImageFont

ap = argparse.ArgumentParser()
ap.add_argument("stack"); ap.add_argument("single"); ap.add_argument("bg16"); ap.add_argument("hx", type=float); ap.add_argument("hy", type=float)
ap.add_argument("out"); ap.add_argument("--title", default="")
a = ap.parse_args()
F = ImageFont.truetype("/System/Library/Fonts/PingFang.ttc", 30)

img = tifffile.imread(a.stack).astype(np.float32); H, W = img.shape[:2]
bg = cv2.resize(np.load(a.bg16), (W, H), interpolation=cv2.INTER_CUBIC)
sky = np.nan_to_num(img - bg)                                       # background-free sky (stack had the ref bg added)
one = np.nan_to_num(np.load(a.single, mmap_mode="r")[:].astype(np.float32))   # star-aligned single frame, bg already removed
cx, cy = int(2 * a.hx + 0.5), int(2 * a.hy + 0.5)


def noise(x):
    s = x[::5, ::5, 1]; d = np.diff(s, axis=1); return 1.4826 * np.median(np.abs(d)) / np.sqrt(2)


def stretch(x, n, k=3.0, top=None):
    """asinh, black at -1 sigma; top = value mapped to white"""
    top = top or np.percentile(x[..., 1], 99.95)
    y = np.arcsinh((x + n) / (k * n)) / np.arcsinh((top + n) / (k * n))
    return (np.clip(y, 0, 1) * 255).astype(np.uint8)


def up(x):                                                          # sensor -> upright (camera in portrait)
    return cv2.rotate(x, cv2.ROTATE_90_COUNTERCLOCKWISE)


def save(arr, path, text):
    im = Image.fromarray(arr); d = ImageDraw.Draw(im)
    d.rectangle([0, 0, im.width, 44], fill=(0, 0, 0)); d.text((10, 4), text, font=F, fill=(255, 220, 0)); im.save(path, quality=92)


n_st, n_one = noise(sky), noise(one)
head = sky[cy - 40:cy + 40, cx - 40:cx + 40, 1]; top = float(np.percentile(head, 99.5))
# 1. whole frame
full = up(stretch(sky, n_st, top=top * 0.6))
full = cv2.resize(full, (full.shape[1] // 3, full.shape[0] // 3), interpolation=cv2.INTER_AREA)
save(full, a.out + "_1_整幅.jpg", f"{a.title}  彗星层（对齐彗头）整幅 1/3 缩小，仅示意拉伸")
# 2. 100 % crop around the nucleus (tail is towards +x on the sensor = up when upright)
x0, x1, y0, y1 = max(0, cx - 500), min(W, cx + 1900), max(0, cy - 700), min(H, cy + 700)
crop = up(stretch(sky[y0:y1, x0:x1], n_st, top=top))
save(crop, a.out + "_2_彗头100%.jpg", f"{a.title}  彗头与彗尾 100%")
# 3. single vs stack, same stretch, nucleus area, 100 %
r = 260
s1 = up(stretch(one[cy - r:cy + r, cx - r:cx + 2 * r], n_one, top=top))
s2 = up(stretch(sky[cy - r:cy + r, cx - r:cx + 2 * r], n_one, top=top))
both = np.hstack([s1, np.zeros((s1.shape[0], 12, 3), np.uint8), s2])
save(both, a.out + "_3_单张vs叠加.jpg", f"左：单张 {a.single.split('/')[-1][:8]}   右：叠加   同一拉伸，100%   噪声 {n_one:.4f} → {n_st:.4f}（降到 {n_st / n_one:.2f}）")
print(f"noise single {n_one:.5f}  stack {n_st:.5f}  ratio {n_st / n_one:.3f}; head peak (G) {top:.4f}")
