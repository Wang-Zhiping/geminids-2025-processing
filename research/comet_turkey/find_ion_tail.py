"""Look for a narrow ion tail along the antisolar direction in the comet-aligned stack.
Enhancement for inspection only: stars removed by a median filter, large-scale background removed, strong stretch."""
import sys, json, math, numpy as np, cv2, tifffile
from PIL import Image, ImageDraw, ImageFont
# usage: find_ion_tail.py STACK.tif REF_bg16.npy HEAD_HALF_X HEAD_HALF_Y ANTI_DX ANTI_DY ARCSEC_PER_FULL_PX OUT_PREFIX LABEL
STK, BG16, HX, HY, ADX, ADY, SCALE, OUT, LAB = sys.argv[1:10]
img = tifffile.imread(STK).astype(np.float32); H, W = img.shape[:2]
bg = cv2.resize(np.load(BG16), (W, H), interpolation=cv2.INTER_CUBIC)
x = np.nan_to_num(img - bg)
s = 4; sm = cv2.resize(x, (W // s, H // s), interpolation=cv2.INTER_AREA)               # 1/4 size
nost = np.dstack([cv2.medianBlur(np.ascontiguousarray(sm[..., c]), 5) for c in range(3)])  # stars out
big = np.dstack([cv2.GaussianBlur(cv2.medianBlur(np.ascontiguousarray(nost[..., c]), 5), (0, 0), 60) for c in range(3)])
hp = nost - big                                                                        # structures < ~100 px (1/4 size)
hx, hy = (2 * float(HX) + 0.5) / s, (2 * float(HY) + 0.5) / s
anti = np.array([float(ADX), float(ADY)]); anti /= np.linalg.norm(anti)
# profiles across the antisolar line at several distances (deg -> px at 1/4 size: 21.1"/px full)
pxdeg = 3600 / float(SCALE) / s
rows = []
for dd in (0.5, 1, 2, 3, 4, 6, 8):
    c = np.array([hx, hy]) + anti * dd * pxdeg; nrm = np.array([-anti[1], anti[0]])
    t = np.arange(-int(3 * pxdeg), int(3 * pxdeg) + 1)
    P = c[None] + t[:, None] * nrm[None]
    ok = (P[:, 0] > 0) & (P[:, 0] < W // s - 1) & (P[:, 1] > 0) & (P[:, 1] < H // s - 1)
    v = np.array([cv2.getRectSubPix(nost, (1, 1), (float(px), float(py)))[0, 0] if o else [np.nan] * 3 for (px, py), o in zip(P, ok)])
    v = cv2.GaussianBlur(v.astype(np.float32).reshape(-1, 1, 3), (1, 0), 3).reshape(-1, 3) if False else v
    g = v[:, 1]; i = np.nanargmax(np.convolve(np.nan_to_num(g), np.ones(9) / 9, 'same'))
    rows.append((dd, t[i] / pxdeg, *(v[i] / np.nanmax([v[i, 1], 1e-9]))))
    print(f'{dd:4.1f} deg along antisolar: brightest ridge at {t[i] / pxdeg:+.2f} deg across, colour R:G:B = {v[i, 0] / v[i, 1]:.2f}:1:{v[i, 2] / v[i, 1]:.2f}')
# images: blue-minus-scaled-green (ion tail CO+ is blue), and high-pass luminance
def st(a, lo, hi): return (np.clip((a - lo) / (hi - lo), 0, 1) ** 0.7 * 255).astype(np.uint8)
L = hp.mean(2); n = 1.4826 * np.median(np.abs(L - np.median(L)))
lum = st(L, -2 * n, 25 * n)
blue = nost[..., 2] - nost[..., 1] * float(np.median(nost[..., 2]) / max(np.median(nost[..., 1]), 1e-9))
blue = blue - cv2.GaussianBlur(blue, (0, 0), 60); nb = 1.4826 * np.median(np.abs(blue - np.median(blue)))
bl = st(blue, -2 * nb, 12 * nb)
def up(a): return cv2.rotate(a, cv2.ROTATE_90_COUNTERCLOCKWISE)
def draw(a, path, label):
    im = cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)
    p0 = (int(hx), int(hy)); p1 = (int(hx + anti[0] * 12 * pxdeg), int(hy + anti[1] * 12 * pxdeg))
    cv2.line(im, p0, p1, (0, 200, 255), 1, cv2.LINE_AA)                                        # antisolar (ion tail) direction
    im = up(im); y0 = 0
    pil = Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)); d = ImageDraw.Draw(pil); f = ImageFont.truetype('/System/Library/Fonts/PingFang.ttc', 22)
    d.rectangle([0, 0, pil.width, 34], fill=(0, 0, 0)); d.text((8, 4), label, font=f, fill=(255, 220, 0)); pil.save(path, quality=92)
draw(lum, OUT + '_ion_1_高通亮度.jpg', LAB + '  去星、去大尺度背景后的亮度（1/4 尺寸）  橙线 = 正背太阳方向（离子尾应在此线上）')
draw(bl, OUT + '_ion_2_偏蓝成分.jpg', LAB + '  只看比周围更蓝的成分（离子尾 CO+ 发蓝光）  橙线 = 正背太阳方向')
