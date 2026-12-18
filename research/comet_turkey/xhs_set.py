#!/usr/bin/env python3
"""Xiaohongshu picture set (1800x2400, 3:4) for the Turkey 50 mm comet picture. No process pictures (alignment,
layers): only the picture, the night as the camera saw it, close-ups, the sky that evening and the data.
Usage: xhs_set.py OUT_DIR"""
import os, sys, json, numpy as np, cv2, rawpy
from PIL import Image, ImageDraw, ImageFont
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
FIN = "/Volumes/My Passport 1/turkey2024/交付/土耳其_50mm_v16_最终导出/土耳其_50mm_v16_最终.jpg"
ARW = "/Volumes/TOSHIBA EXT/PHOTO/turkey/10641020/WZP02600.ARW"
PATH = "/private/tmp/claude-501/s/943032248979/scratchpad/path.json"
W, H = 1800, 2400
F = "/System/Library/Fonts/PingFang.ttc"
font = lambda s, bold=False: ImageFont.truetype(F, s, index=(8 if bold else 2))   # PingFang SC semibold / regular
GOLD, WHITE, GREY = (242, 200, 92), (240, 240, 240), (170, 170, 175)

def save(im, name): im.convert("RGB").save(os.path.join(OUT, name), quality=95); print("wrote", name)
def fit(img, w, h):           # cover-crop numpy RGB to w x h (centre)
    ih, iw = img.shape[:2]; s = max(w / iw, h / ih); r = cv2.resize(img, (int(iw * s + .5), int(ih * s + .5)), interpolation=cv2.INTER_AREA)
    y0, x0 = (r.shape[0] - h) // 2, (r.shape[1] - w) // 2; return r[y0:y0 + h, x0:x0 + w]
def panel(d, x, y, w, h, fill=(255, 255, 255, 24)): d.rounded_rectangle([x, y, x + w, y + h], 22, fill=fill)
def shade(im, y0, y1, top=0.0, bot=0.85):   # dark gradient band for text
    a = np.zeros((H, W), np.float32); a[y0:y1] = np.linspace(top, bot, y1 - y0)[:, None]
    base = np.asarray(im).astype(np.float32); base *= 1 - a[..., None]; return Image.fromarray(base.astype(np.uint8))

fin = cv2.imread(FIN)[..., ::-1]; fh, fw = fin.shape[:2]          # 4408 x 6760 upright
# ---- 01 cover: 3:4 crop, comet and tree, title
c = fin[400:400 + int(fw * 4 / 3), :]; im = Image.fromarray(cv2.resize(c, (W, H), interpolation=cv2.INTER_AREA))
im = shade(im, 0, 420, 0.55, 0.0); d = ImageDraw.Draw(im)
d.text((80, 90), "土耳其 · 孤树与彗星", font=font(92, True), fill=WHITE)
d.text((84, 215), "C/2023 A3 紫金山–阿特拉斯  2024.10.19", font=font(46), fill=GOLD)
save(im, "01_封面_3比4.jpg")

# ---- 02 the night as the camera saw it: one 10 s frame, camera JPG, vs the final
with rawpy.imread(ARW) as r: cam = cv2.imdecode(np.frombuffer(r.extract_thumb().data, np.uint8), cv2.IMREAD_COLOR)[..., ::-1]
if cam.shape[1] > cam.shape[0]: cam = np.ascontiguousarray(np.rot90(cam, -1))
im = Image.new("RGB", (W, H), (14, 15, 20)); d = ImageDraw.Draw(im)
d.text((80, 80), "那晚有多亮", font=font(84, True), fill=WHITE)
d.text((82, 195), "左：相机单张直出（10 秒 · ISO 1600 · f/2）  右：成片", font=font(40), fill=GREY)
pw, ph = 800, 1227; y = 300
for i, x in enumerate((70, 930)):
    src = cam if i == 0 else fin; im.paste(Image.fromarray(fit(src, pw, ph)), (x, y))
d.text((70, y + ph + 30), "单张", font=font(44, True), fill=GOLD); d.text((930, y + ph + 30), "成片", font=font(44, True), fill=GOLD)
lines = ["93% 的亏凸月刚从身后升起，天空被照成灰蓝色，", "地面也被月光照亮——单张里几乎看不清彗尾。",
         "彗星就在西边低空，离山脊越来越近。", "成片的地面按相机直出的亮度还原，", "彗尾来自 35mm 的 35 张叠加，才能从月光里拉出来。"]
for k, t in enumerate(lines): d.text((80, y + ph + 130 + k * 66), t, font=font(42), fill=WHITE)
save(im, "02_那晚有多亮_单张vs成片.jpg")

# ---- 03 comet close-up at 100 %
hx, hy = 1719, 3703
crop = fin[hy - 1650:hy + 250, hx - 700:hx + 725]          # 1900 x 1425 -> 3:4 = 1425 x 1900
im = Image.fromarray(cv2.resize(crop, (W, H), interpolation=cv2.INTER_CUBIC)); im = shade(im, 0, 360, 0.6, 0.0); d = ImageDraw.Draw(im)
d.text((80, 80), "彗星局部", font=font(84, True), fill=WHITE); d.text((82, 195), "约 100% 原始像素 · 彗头与尘埃尾", font=font(42), fill=GOLD)
save(im, "03_彗星局部_100%.jpg")

# ---- 04 the lone tree and the comet head
crop = fin[hy - 1150:hy + 1250, 1100:2900]                   # 2400 x 1800: head and tree crown
im = Image.fromarray(cv2.resize(crop, (W, H), interpolation=cv2.INTER_AREA)); im = shade(im, 0, 360, 0.6, 0.0); d = ImageDraw.Draw(im)
d.text((80, 80), "孤树", font=font(84, True), fill=WHITE); d.text((82, 195), "彗头就挂在树冠左边，离落山不到 20 分钟", font=font(42), fill=GOLD)
save(im, "04_孤树局部.jpg")

# ---- 05 the sky that evening: comet path toward the ridge
P = json.load(open(PATH)); sc = W / fw
base = cv2.resize(fin, (W, int(fh * sc)), interpolation=cv2.INTER_AREA)[300:300 + H - 520]
im = Image.new("RGB", (W, H), (14, 15, 20)); im.paste(Image.fromarray(base), (0, 520)); d = ImageDraw.Draw(im)
pts = [(x * sc, y * sc - 300 + 520, m, lab) for m, lab, x, y in P if 0 <= x * sc < W and 520 <= y * sc - 300 + 520 < H and m <= 30]
d.line([(x, y) for x, y, _, _ in pts], fill=GOLD + (255,), width=4)
for x, y, m, lab in pts:
    if m % 10 == 0:
        r = 9; col = (255, 110, 80) if m == 0 else GOLD; d.ellipse([x - r, y - r, x + r, y + r], fill=col)
        d.text((x + 18, y - 22), lab, font=font(34, True), fill=col)
d.text((80, 80), "那晚的天空", font=font(84, True), fill=WHITE)
for k, t in enumerate(["彗星沿这条线向右下落，每 10 分钟下沉约 1.5°（三个月亮的宽度）",
                       "20:42 拍下这张（红点），约 20:57 落到山脊后面",
                       "太阳在地平线下 30°；93% 的月亮在身后东北方，高 13°"]):
    d.text((82, 200 + k * 64), t, font=font(40), fill=GREY if k else WHITE)
save(im, "05_那晚的天空_彗星落山.jpg")

# ---- process pictures
import tifffile
WK = "/Volumes/My Passport 1/turkey2024/work/"; FR = "/Volumes/DATA/turkey2024_tmp/b50_frames/"; DL = "/Volumes/My Passport 1/turkey2024/交付/"
n = 0.0012741197276821374; top = 1.0026; kk = 3; sb = 0.3; den = np.arcsinh((top + (1 - sb) * n) / (kk * n))
fs = lambda x: np.clip(np.arcsinh((x + (1 - sb) * n) / (kk * n)) / den, 0, 1)
finv = lambda y: np.sinh(y * den) * kk * n - (1 - sb) * n
def getup(arr, U0, U1, V0, V1, xoff=0):
    s_ = np.asarray(arr[U0 + 140:U1 + 140, 6899 - V1 + 1 - xoff:6899 - V0 + 1 - xoff]).astype(np.float32); return np.ascontiguousarray(np.rot90(s_, 1))
def flat(x):
    q = 8; h, w = x.shape[:2]; l = cv2.resize(x, (w // q, h // q), interpolation=cv2.INTER_AREA)
    for _ in range(3): l = np.dstack([cv2.medianBlur(np.ascontiguousarray(l[..., c]), 5) for c in range(3)])
    l = cv2.GaussianBlur(l, (0, 0), 6); return x - cv2.resize(l, (w, h), interpolation=cv2.INTER_CUBIC)
u8 = lambda x: (np.clip(x, 0, 1) * 255 + .5).astype(np.uint8)
def title(d, t, sub):
    d.text((80, 80), t, font=font(84, True), fill=WHITE); d.text((82, 195), sub, font=font(42), fill=GREY)
def card(): im = Image.new("RGB", (W, H), (14, 15, 20)); return im, ImageDraw.Draw(im)
def text_lines(d, y, lines, size=42):
    for k_, t in enumerate(lines): d.text((80, y + k_ * int(size * 1.6)), t, font=font(size), fill=WHITE)

# ---- 06 one frame vs stack, tail at 100 %
st = tifffile.imread(WK + "b50c/b50c_star_p_linear32.tif"); one = np.load(FR + "WZP02600_star.npy", mmap_mode="r")
U0, U1, V0, V1 = 1050, 1800, 2250, 3750
cl = tifffile.imread(WK + "彗星图层检查_50mm_接尾/彗星图层_线性_32bit.tif")[V0:V1, U0:U1]
skyc = finv(np.percentile(fin[V0:V1, U0:U1].reshape(-1, 3).astype(np.float32) / 255, 20, 0))
prep = lambda x: fs(x - (x - cl - flat(x - cl)) + skyc)
A, B = prep(getup(st, U0, U1, V0, V1)), prep(getup(one, U0, U1, V0, V1))
im, d = card(); title(d, "一张 vs 94 张", "同一块天空的 100% 局部 · 左：单张 10 秒  右：94 张叠加")
pw = 795; ph = int(pw * (V1 - V0) / (U1 - U0))
for i, (x_, img) in enumerate(((70, B), (W - 70 - pw, A))):
    im.paste(Image.fromarray(u8(cv2.resize(img, (pw, ph), interpolation=cv2.INTER_AREA))), (x_, 300))
text_lines(d, 300 + ph + 60, ["单张里彗尾淹没在噪点和月光里；", "94 张对齐后叠加，噪点降到约十分之一，彗尾和暗星都出来了。"])
save(im, "06_单张vs叠加.jpg"); del st

# ---- 07 two alignments: stars vs ground (equatorial mount: stars fixed, ground drifts)
st = tifffile.imread(WK + "b50c/b50c_star_p_linear32.tif"); gd = tifffile.imread(WK + "b50c/b50c_ground_nopeople_rl10_linear32.tif")
U0, U1, V0, V1 = 2000, 2800, 3150, 4750
a_ = getup(st, U0, U1, V0, V1); g_ = getup(gd, U0, U1, V0, V1)
def show(x):
    lo = np.percentile(x, 0.5, (0, 1)); hi = np.percentile(x, 99.9, (0, 1)); y = np.clip((x - lo) / (hi - lo), 0, 1); return 0.85 * y ** 0.8
im, d = card(); title(d, "两种对齐", "赤道仪跟着星星转，地面在画面里慢慢移动")
pw = 795; ph = int(pw * (V1 - V0) / (U1 - U0))
for x_, img in ((70, a_), (W - 70 - pw, g_)): im.paste(Image.fromarray(u8(cv2.resize(show(img), (pw, ph), interpolation=cv2.INTER_AREA))), (x_, 300))
d.text((70, 300 + ph + 25), "按星星对齐", font=font(46, True), fill=GOLD); d.text((W - 70 - pw, 300 + ph + 25), "按地面对齐", font=font(46, True), fill=GOLD)
text_lines(d, 300 + ph + 120, ["左：星点锐利，孤树被拖成重影；右：孤树清楚，星星拖成短线。", "当晚来不及单独拍地面，地面只能从同一批照片里重新对齐。"], 40)
save(im, "07_两种对齐_星空与地面.jpg"); del st, gd

# ---- 08 comet layer on black (as in the final: 35 mm comet + 18 % copy + 50 mm ion tail)
r16 = lambda p_: tifffile.imread(p_)[..., :3].astype(np.float32) / 65535
c35 = r16(DL + "土耳其_50mm_v10_35mm彗星对比/图层_彗星_35mm完整_对齐到50mm_黑底_线性减淡_16bit.tif")
ion = r16(DL + "土耳其_50mm_v10/图层3_彗星_离子尾_颜色分解_黑底_线性减淡_16bit.tif")
com = np.clip(1.18 * c35, 0, 1); gr_ = tifffile.imread(DL + "土耳其_50mm_v10/图层4_地景_初步抠图_透明底_16bit.tif")[..., 3:].astype(np.float32) / 65535
com = com * (1 - gr_); comv = np.clip(2.5 * com, 0, 1)   # under the ground hidden as in the final; shown 2.5x brighter
im = Image.fromarray(u8(cv2.resize(comv[hy - 2600:hy + 600, hx - 1000:hx + 1400], (W, H), interpolation=cv2.INTER_AREA)))
d = ImageDraw.Draw(im); title(d, "彗星层（黑底）", "星星和天空去掉后，只剩彗星本身（提亮显示）")
text_lines(d, H - 260, ["彗星相对星星每小时挪 9 角分，所以同一批照片要叠两遍：", "一遍按星星对齐，一遍跟着彗星走。"], 40)
save(im, "08_彗星层_黑底.jpg")

# ---- 09 layers
sky = r16(DL + "土耳其_50mm_v15_星空修复/图层_星空clean_v15_山脊上方拉平_16bit.tif")
glow = 0.4 * r16(DL + "土耳其_50mm_v10_星空clean图层/图层_天光_更蓝_黑底_线性减淡_16bit.tif")
gr = tifffile.imread(DL + "土耳其_50mm_v10_边缘修复/图层_地景_去浅色边_透明底_16bit.tif").astype(np.float32) / 65535
chk = ((np.indices(gr.shape[:2]).sum(0) // 120) % 2)[..., None] * 0.08 + 0.12
grd = gr[..., 3:] * gr[..., :3] + (1 - gr[..., 3:]) * chk
tiles = [("星空（提亮）", np.clip(3 * sky * (1 - gr[..., 3:]), 0, 1)), ("彗星（提亮）", comv), ("月光天光", glow), ("地景", grd)]
im, d = card(); title(d, "分层合成", "四层分别处理，最后叠在一起")
tw, th = 600, 920
for k_, (nm, x) in enumerate(tiles):
    X = 240 + (k_ % 2) * (tw + 120); Y = 300 + (k_ // 2) * (th + 100)
    im.paste(Image.fromarray(u8(cv2.resize(x, (tw, th), interpolation=cv2.INTER_AREA))), (X, Y)); d.text((X, Y + th + 18), nm, font=font(44, True), fill=GOLD)
save(im, "09_分层.jpg")

# ---- 10 data
im = Image.fromarray(fit(fin, W, H)); im = Image.fromarray((np.asarray(im) * 0.18).astype(np.uint8)).convert("RGBA")
ov = Image.new("RGBA", (W, H), (0, 0, 0, 0)); do = ImageDraw.Draw(ov)
rows = [("时间", "当地 20:17 – 20:49"), ("星空", "50mm · 94 张 = 11 分 40 秒"), ("彗星", "35mm · 35 张 = 5 分 40 秒"),
        ("地景", "50mm · 54 张 = 8 分 20 秒（去掉有人走过的帧）"), ("月亮", "93% 亏凸月，高 13°，在身后"), ("画幅", "4408 × 6760 像素")]
for k_ in range(len(rows)): do.rounded_rectangle([70, 420 + k_ * 150, W - 70, 540 + k_ * 150], 22, fill=(255, 255, 255, 26))
im = Image.alpha_composite(im, ov); d = ImageDraw.Draw(im)
d.text((80, 110), "这张图的数据", font=font(92, True), fill=WHITE)
d.text((84, 240), "2024.10.19 土耳其安塔利亚附近 · 赤道仪跟踪", font=font(42), fill=GREY)
d.text((84, 300), "Sony A7C II + E 50mm F1.8 / E 35mm F1.4 · ISO 800–1600 · 单张 5 / 10 秒", font=font(40), fill=GREY)
for k_, (a1, b1) in enumerate(rows):
    y = 420 + k_ * 150; d.text((110, y + 30), a1, font=font(50, True), fill=GOLD); w1 = d.textlength(a1, font=font(50, True)); d.text((110 + w1 + 40, y + 32), b1, font=font(46), fill=WHITE)
for k_, t in enumerate(["说明：这是合成作品。星空、彗星、地景分别对齐叠加后合成；", "彗星取自同一晚稍早的 35mm（20:17–20:31），按星空放回 20:42 的位置；", "天空亮度和颜色参考相机原图。"]):
    d.text((80, H - 260 + k_ * 60), t, font=font(36), fill=GREY)
save(im, "10_数据总结.jpg")
