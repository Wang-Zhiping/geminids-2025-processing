#!/usr/bin/env python3
"""Three more pictures of the Xiaohongshu set: the whole pipeline on one card, cleaning of the star layer (before/after)
and the ground edge (before/after, with the reviewer's scores).  Usage: xhs_extra.py OUT_DIR BEFORE_JPG AFTER_JPG EDGE_TILES_JPG"""
import os, sys, numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
OUT, BEF, AFT, EDGE = sys.argv[1:5]
W, H = 1800, 2400; F = "/System/Library/Fonts/PingFang.ttc"
font = lambda s, bold=False: ImageFont.truetype(F, s, index=(8 if bold else 2))
GOLD, WHITE, GREY, BG = (242, 200, 92), (240, 240, 240), (170, 170, 175), (14, 15, 20)
def card(t, sub):
    im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im, "RGBA"); d.text((80, 80), t, font=font(84, True), fill=WHITE); d.text((82, 195), sub, font=font(40), fill=GREY); return im, d
def save(im, n): im.save(os.path.join(OUT, n), quality=95); print("wrote", n)
rs = lambda x, w, h: Image.fromarray(cv2.resize(x, (w, h), interpolation=cv2.INTER_AREA))

# ---- 11 pipeline
im, d = card("完整流程", "从 RAW 到分层 PSD，一共九步")
steps = [("显影", "热像素、去马赛克、相机色彩 → 线性，全程不做伽马"),
         ("平场", "没拍平场：用当晚的照片合成暗角和灰尘图"),
         ("解算", "解出每张照片对着天上哪里，再算彗星每分钟走多远"),
         ("三次叠加", "同一批照片：按星星对齐、按彗头对齐、按地面对齐"),
         ("分层", "星空 − 彗星、黑底彗星、天光、地景，各存一层"),
         ("清理星空层", "去偏色、去地平线黄带、补颗粒、拉平山脊上方"),
         ("抠地景", "一个 agent 抠，另一个 agent 看 100% 小图打分，10 轮"),
         ("进 Photoshop", "脚本把新图层放进 PSD，另存新文件，不碰我的调整"),
         ("导出", "JPG、16 位 PNG、32 位 TIFF、iOS HDR")]
y = 320
for i, (a, b) in enumerate(steps):
    d.rounded_rectangle([70, y, W - 70, y + 196], 22, fill=(255, 255, 255, 22))
    d.text((110, y + 38), f"{i + 1}", font=font(96, True), fill=GOLD); d.text((240, y + 30), a, font=font(54, True), fill=WHITE); d.text((240, y + 112), b, font=font(38), fill=GREY); y += 218
d.text((80, H - 90), "每一步都用数字验收，再放大到 100% 看一遍。", font=font(40), fill=WHITE)
save(im, "11_完整流程.jpg")

# ---- 12 star layer cleaning
b = cv2.imread(BEF)[..., ::-1]; a = cv2.imread(AFT)[..., ::-1]
im, d = card("清理天空", "上：清理前  下：清理后（地面亮度也不同，是后来我自己提亮的）")
for k, x in enumerate((b, a)):
    Y = 300 + k * 640; im.paste(rs(x[2900:4500], 1660, 602), (70, Y)); d.text((90, Y + 16), "清理前" if k == 0 else "清理后", font=font(44, True), fill=GOLD)
Y = 1590
for k, x in enumerate((b, a)):
    X = 70 + k * 850; im.paste(rs(x[3650:4350, 3200:4300], 810, 515), (X, Y)); d.text((X + 16, Y + 12), "右侧山脊 · 前" if k == 0 else "右侧山脊 · 后", font=font(40, True), fill=GOLD)
for k, t in enumerate(["叠加后的天空并不干净：地平线上一条相机直出里没有的黄带，", "右侧山脊上方一块灰斑、一条暗带。", "逐个找出来，用同一高度的干净天空做参照去掉，只留向地平线平滑变亮。"]):
    d.text((80, 2150 + k * 62), t, font=font(40), fill=WHITE)
save(im, "12_清理天空_前后.jpg")

# ---- 13 ground edge and the reviewer's scores
e = cv2.imread(EDGE)[..., ::-1]; eh, ew = e.shape[:2]; h = 1560; w = int(ew * h / eh)
im, d = card("抠图与监工", "边缘 100% 小图 · 左：修之前  右：修之后")
im.paste(rs(e, w, h), ((W - w) // 2, 290))
d.text((80, 1900), "监工 agent 的打分（10 分制）", font=font(48, True), fill=GOLD)
xs = [("第 1 轮", "3"), ("…", "7.5"), ("…", "8"), ("第 10 轮", "8.5"), ("孤树", "9")]
for k, (t, s) in enumerate(xs):
    X = 80 + k * 330; d.rounded_rectangle([X, 1980, X + 300, 2180], 22, fill=(255, 255, 255, 22)); d.text((X + 30, 1996), t, font=font(38), fill=GREY); d.text((X + 30, 2050), s, font=font(100, True), fill=WHITE)
d.text((80, 2215), "每轮看 15 张小图，新旧并排，列出毛病（灰斑、硬边、偏色、白边）再打回。", font=font(38), fill=WHITE)
d.text((80, 2275), "放大看树枝缝里仍有瑕疵——并不完美。", font=font(38), fill=GREY)
save(im, "13_抠图与监工.jpg")
