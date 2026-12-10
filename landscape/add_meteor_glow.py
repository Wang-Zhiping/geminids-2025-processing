# soft glow for the meteors of a finished canvas (same recipe as research/final_layers/meteor_glow.py), as one more Linear-Dodge layer
# usage: add_meteor_glow.py IN_PREFIX OUT_DIR NAME_A NAME_B     (the two meteor layers written by export_split_meteor_glow.py)
import sys, os, numpy as np, tifffile, cv2
from pytoshop.user import nested_layers as nl
from pytoshop import enums, image_data
IN, OUT, NA, NB = sys.argv[1:5]; p = lambda n: os.path.join(OUT, n); rd = lambda n: tifffile.imread(p(n))
A = rd(NA + "_32bit.tif"); B = rd(NB + "_32bit.tif"); m = np.clip(A + B, 0, 1); H, W = m.shape[:2]
def glow(x, k=1.0):                              # k: the fainter set is lifted to the brightness of the other before the (non-linear) recipe,
    lin = np.clip(x * k, 0, 1) ** 2.2            # then scaled back, so its glow has the same strength relative to the meteor itself
    g = 0.7 * cv2.GaussianBlur(lin, (0, 0), 3) + 0.3 * cv2.GaussianBlur(lin, (0, 0), 9)
    return (np.clip(g * 1.3, 0, 1) ** (1 / 2.2) * 0.45 / k).astype(np.float32)
med = lambda x: float(np.median(x.max(2)[x.max(2) > 0.1])); kB = float(np.clip(med(A) / med(B), 1, 4)); print("glow boost for", NB, round(kB, 2))
g = glow(A) + glow(B, kB)
u16 = lambda x: (np.clip(x, 0, 1) * 65535 + .5).astype(np.uint16)
tifffile.imwrite(p("图层2b3_流星柔光_黑底_16bit.tif"), u16(g), photometric="rgb", compression="zlib"); tifffile.imwrite(p("图层2b3_流星柔光_黑底_32bit.tif"), g, photometric="rgb")
ld = lambda n: np.load(IN + "_L_" + n + ".npy"); gr = ld("ground"); a = ld("alpha"); comp = ld("comp"); sky = rd("图层2a_天空_无流星_32bit.tif")
new = np.clip(a[..., None] * gr + (1 - a[..., None]) * (sky + A + B + g), 0, 1)
cv2.imwrite(p("最终合成_加柔光.jpg"), (new * 255 + .5).astype(np.uint8)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
tifffile.imwrite(p("最终合成_加柔光_16bit_PS版.tif"), u16(new), photometric="rgb", compression="zlib"); tifffile.imwrite(p("最终合成_加柔光_32bit完整版.tif"), new.astype(np.float32), photometric="rgb")
ys, xs = np.nonzero(m.max(2) > 0.5); i = len(ys) // 2; y = int(np.clip(ys[i] - 350, 0, H - 700)); x = int(np.clip(xs[i] - 500, 0, W - 1000))
cv2.imwrite(p("对比_无柔光vs有柔光.jpg"), (np.hstack([comp[y:y + 700, x:x + 1000], new[y:y + 700, x:x + 1000]]) * 255).astype(np.uint8)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
def layer(name, rgb, alpha=None, visible=True, mode=enums.BlendMode.normal):
    ch = {i: u16(rgb[..., i]) for i in range(3)}; ch[-1] = u16(alpha) if alpha is not None else np.full((H, W), 65535, np.uint16)
    return nl.Image(name=name, visible=visible, opacity=255, blend_mode=mode, top=0, left=0, bottom=H, right=W, channels=ch)
LD = enums.BlendMode.linear_dodge
layers = [layer("地景_已抠好(透明底)", gr, a), layer("地景_完整未抠(备用)", gr, None, False), layer("流星柔光_黑底(线性减淡)", g, None, True, LD),
          layer(NB.split("_", 1)[1] + "(线性减淡)", B, None, True, LD), layer(NA.split("_", 1)[1] + "(线性减淡)", A, None, True, LD), layer("天空_无流星", sky)]
psd = nl.nested_layers_to_psd(layers, color_mode=enums.ColorMode.rgb, depth=enums.ColorDepth.depth16, size=(W, H), compression=enums.Compression.raw)
psd.image_data = image_data.ImageData(channels=np.ascontiguousarray(u16(new).transpose(2, 0, 1)), compression=enums.Compression.raw)
with open(p("最终合成_分层.psd"), "wb") as fd: psd.write(fd)
print("glow max %.3f ; final changed by max %.3f" % (g.max(), np.abs(new - comp).max()))
