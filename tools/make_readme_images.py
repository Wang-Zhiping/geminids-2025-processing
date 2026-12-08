"""Before/after images for the README (small JPGs in docs/images).
Paths: WORK = processed data folder, RAW = original RAW folder (edit or pass as arguments)."""
import json, os, sys, numpy as np, tifffile, cv2, rawpy
from PIL import Image, ImageDraw, ImageFont
WORK = sys.argv[1] if len(sys.argv) > 1 else "/data/meteor_work"
RAW = sys.argv[2] if len(sys.argv) > 2 else "/data/raw"
OUT = os.path.join(os.path.dirname(__file__), "..", "docs", "images")
FONT = "/System/Library/Fonts/PingFang.ttc"
L = f"{WORK}/sky_layers/"; W = f"{WORK}/work_finals/"; X = "sony_A_2251-0134_ref2302"
lj = json.load(open(L + X + "_sky_starcal_bgfree_d4_LOOK_f32.json"))
lo, span = np.array(lj["black_point_rgb"], np.float32), float(lj["span"])
look = lambda a, lo=lo, span=span: np.clip(np.arcsinh(np.clip((a - lo) / span, 0, None) * 30) / np.arcsinh(30), 0, 1)
rd = lambda f: np.nan_to_num(tifffile.imread(f)[..., :3].astype(np.float32))

def auto_look(a):                                   # own black point / span (used before calibration)
    v = a[::5, ::5].reshape(-1, 3); b = np.percentile(v, 5, axis=0); s = float(np.max(np.percentile(v, 99.8, axis=0) - b))
    return look(a, b.astype(np.float32), s)

def pair(a, b, ta, tb, name, crop=None, w=900):
    ims = []
    for im, t in [(a, ta), (b, tb)]:
        if crop: x0, y0, x1, y1 = crop; im = im[y0:y1, x0:x1]
        h = int(im.shape[0] * w / im.shape[1])
        p = Image.fromarray((cv2.resize(np.clip(im, 0, 1), (w, h), interpolation=cv2.INTER_AREA) * 255).astype(np.uint8))
        d = ImageDraw.Draw(p); f = ImageFont.truetype(FONT, 30)
        d.rectangle((0, 0, w, 48), fill=(0, 0, 0)); d.text((12, 6), t, font=f, fill=(255, 255, 255)); ims.append(p)
    c = Image.new("RGB", (2 * w + 10, ims[0].height), (255, 255, 255)); c.paste(ims[0], (0, 0)); c.paste(ims[1], (w + 10, 0))
    c.save(os.path.join(OUT, name), quality=85); print(name)

ORION = (3500, 2500, 5300, 3800); ZOOM = (3300, 1400, 3900, 1800)
# 1 single frame vs stack
with rawpy.imread(f"{RAW}/A7C2/10051213/WZP09398.ARW") as r:
    one = r.postprocess(use_camera_wb=True, half_size=True, output_bps=16, gamma=(1, 1), no_auto_bright=True).astype(np.float32) / 65535
stack = rd(L + X + "_sky_linear_f32.tif")
hc = int(one.shape[1] * stack.shape[0] / stack.shape[1]); y0 = (one.shape[0] - hc) // 2
one = auto_look(cv2.resize(one[y0:y0 + hc], (stack.shape[1], stack.shape[0])))   # same aspect as the canvas
pair(one, auto_look(stack), "单张原片（15 秒，同样拉伸）", "602 张对齐 + σ-clip 加权堆栈", "01_single_vs_stack.jpg")
pair(one, auto_look(stack), "单张（局部）", "堆栈（局部）", "01b_single_vs_stack_zoom.jpg", crop=ZOOM)
# 2 colour calibration + background
d4 = rd(L + X + "_sky_starcal_bgfree_d4_linear_f32.tif")
pair(auto_look(stack), look(d4), "堆栈（未校色、有光污染梯度）", "星色校准 + 4 阶去背景", "02_background.jpg"); del stack
# 3 H-alpha
ha = rd(W + X + "_d4_ha_x2_linear_f32.tif")
pair(look(d4), look(ha), "索尼原图", "加入尼康 Hα（×2）", "03_halpha.jpg")
pair(look(d4), look(ha), "索尼原图（猎户座）", "加入尼康 Hα ×2（猎户座）", "03b_halpha_orion.jpg", crop=ORION); del d4
# 4 star reduction
hal = look(ha); st = np.clip(rd(W + X + "_d4_ha_x2_starred_LOOK_f32.tif"), 0, 1)
pair(hal, st, "缩星前（局部 1:1）", "缩星后（局部 1:1）", "04_star_reduce_zoom.jpg", crop=ZOOM)
# 5 meteors
m = tifffile.imread(f"{WORK}/claude_sony/sky/meteors_A_ref2302/A2302_moved_meteors_linear_f32.tif").astype(np.float32)
withm = np.clip(st + (look(ha + m) - hal), 0, 1)
pair(st, withm, "堆栈星空（流星已被 σ-clip 去掉）", "加上 162 颗流星（绕辐射点平移后）", "05_meteors.jpg")
