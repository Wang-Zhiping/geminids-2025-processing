# Sony final with the designed meteor layers: sky without meteors (no dark band beside the old trails) + meteor body + glow + ground.
# usage: sony_final_e3.py OUT_DIR BODY_32bit GLOW_32bit      (writes layer TIFFs, finals and a NEW layered PSD in OUT_DIR)
import sys, os, glob, numpy as np, tifffile, cv2
from pytoshop.user import nested_layers as nl
from pytoshop import enums, image_data
OUT, fB, fG = sys.argv[1:4]; os.makedirs(OUT, exist_ok=True); p = lambda n: os.path.join(OUT, n)
M = "/Volumes/My Passport/meteor_work/"; D = M + "output/大山合成_草稿/"; S = M + "output/索尼广角_尼康Hα混合/"
old = np.load(D + "v8final_L_sky.npy"); new = np.load(D + "v8nomet3_L_sky.npy"); H, W = old.shape[:2]
z = np.zeros((H, W), np.float32)
for f in ("2.5_*16bit_PS版.tif", "2.6_*16bit_PS版.tif"):
    t = tifffile.imread(glob.glob(S + f)[0])[..., :3].max(2).astype(np.float32) / 65535; z[:t.shape[0]] = np.maximum(z[:t.shape[0]], t[:, :W])
m = cv2.GaussianBlur(cv2.dilate((z > 0.004).astype(np.uint8), np.ones((11, 11), np.uint8)).astype(np.float32), (0, 0), 3)[..., None]
sky = old * (1 - m) + new * m; del old, new, m          # the finished sky everywhere, the meteor-free compose only where meteors were
B = tifffile.imread(fB); G = tifffile.imread(fG); g = np.load(D + "v8final_L_ground.npy"); a = np.load(D + "v8final_L_alpha.npy")
comp = np.clip(a[..., None] * g + (1 - a[..., None]) * (sky + B + G), 0, 1)
u16 = lambda x: (np.clip(x, 0, 1) * 65535 + .5).astype(np.uint16)
for n, x in (("图层1_天空_无流星", sky), ("图层2_流星本体_黑底_线性减淡", B), ("图层3_流星柔光_黑底_线性减淡", G)):
    tifffile.imwrite(p(n + "_16bit.tif"), u16(x), photometric="rgb", compression="zlib"); tifffile.imwrite(p(n + "_32bit.tif"), x.astype(np.float32), photometric="rgb")
tifffile.imwrite(p("图层4_地景_已抠好_透明底_16bit.tif"), np.dstack([u16(g), u16(a)]), photometric="rgb", extrasamples=["unassalpha"], compression="zlib")
cv2.imwrite(p("最终合成.jpg"), (comp * 255 + .5).astype(np.uint8)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
tifffile.imwrite(p("最终合成_16bit_PS版.tif"), u16(comp), photometric="rgb", compression="zlib"); tifffile.imwrite(p("最终合成_32bit完整版.tif"), comp.astype(np.float32), photometric="rgb")
def layer(name, rgb, alpha=None, visible=True, mode=enums.BlendMode.normal):
    ch = {i: u16(rgb[..., i]) for i in range(3)}; ch[-1] = u16(alpha) if alpha is not None else np.full((H, W), 65535, np.uint16)
    return nl.Image(name=name, visible=visible, opacity=255, blend_mode=mode, top=0, left=0, bottom=H, right=W, channels=ch)
LD = enums.BlendMode.linear_dodge
layers = [layer("地景_已抠好(透明底)", g, a), layer("地景_完整未抠(备用)", g, None, False), layer("流星柔光_黑底(线性减淡)", G, None, True, LD), layer("流星本体_黑底(线性减淡)", B, None, True, LD), layer("天空_无流星", sky)]
psd = nl.nested_layers_to_psd(layers, color_mode=enums.ColorMode.rgb, depth=enums.ColorDepth.depth16, size=(W, H), compression=enums.Compression.raw)
psd.image_data = image_data.ImageData(channels=np.ascontiguousarray(u16(comp).transpose(2, 0, 1)), compression=enums.Compression.raw)
with open(p("最终合成_分层.psd"), "wb") as fd: psd.write(fd)
print("written", OUT)
