# sky (no meteors) and meteors as separate layers on the final canvas, + layered PSD.  sky_no_meteors + meteors (Linear Dodge) = final sky layer, exactly.
# usage: export_split_layers.py IN_PREFIX NOMET_PREFIX OUT_DIR METEORLAYER [METEORLAYER...]   (meteor layers in the sky frame, top-left aligned)
import sys, os, numpy as np, tifffile, cv2
from pytoshop.user import nested_layers as nl
from pytoshop import enums, image_data
IN, NM, OUT = sys.argv[1:4]; ld = lambda p, n: np.load(p + "_L_" + n + ".npy")
old = ld(IN, "sky"); H, W = old.shape[:2]; mask = np.zeros((H, W), np.uint8)
for f in sys.argv[4:]:
    t = tifffile.imread(f)[..., :3].max(2) > 0; h, w = min(H, t.shape[0]), min(W, t.shape[1]); mask[:h, :w] |= t[:h, :w]
mask = cv2.GaussianBlur(cv2.dilate(mask, np.ones((9, 9), np.uint8)).astype(np.float32), (0, 0), 2)[..., None]
met = np.clip(old - ld(NM, "sky"), 0, None) * mask; sky = old - met; del mask
u16 = lambda x: (np.clip(x, 0, 1) * 65535 + .5).astype(np.uint16); p = lambda n: os.path.join(OUT, n)
tifffile.imwrite(p("图层2a_天空_无流星_16bit.tif"), u16(sky), photometric="rgb", compression="zlib"); tifffile.imwrite(p("图层2a_天空_无流星_32bit.tif"), sky, photometric="rgb")
tifffile.imwrite(p("图层2b_流星_黑底_线性减淡(添加)_16bit.tif"), u16(met), photometric="rgb", compression="zlib"); tifffile.imwrite(p("图层2b_流星_黑底_线性减淡(添加)_32bit.tif"), met, photometric="rgb")
g = ld(IN, "ground"); a = ld(IN, "alpha"); comp = ld(IN, "comp")
chk = a[..., None] * g + (1 - a[..., None]) * (sky + met); print(OUT, "sky+meteors+ground vs final: max diff %.2e ; meteor px>0.01: %d ; meteor max %.3f" % (np.abs(chk - comp).max(), int((met.max(2) > 0.01).sum()), met.max())); del chk
def layer(name, rgb, alpha=None, visible=True, mode=enums.BlendMode.normal):
    ch = {i: u16(rgb[..., i]) for i in range(3)}; ch[-1] = u16(alpha) if alpha is not None else np.full((H, W), 65535, np.uint16)
    return nl.Image(name=name, visible=visible, opacity=255, blend_mode=mode, top=0, left=0, bottom=H, right=W, channels=ch)
layers = [layer("地景_已抠好(透明底)", g, a), layer("地景_完整未抠(备用)", g, None, False), layer("流星(线性减淡)", met, None, True, enums.BlendMode.linear_dodge),
          layer("天空_无流星", sky), layer("天空_含流星(备用)", old, None, False)]
psd = nl.nested_layers_to_psd(layers, color_mode=enums.ColorMode.rgb, depth=enums.ColorDepth.depth16, size=(W, H), compression=enums.Compression.raw)
psd.image_data = image_data.ImageData(channels=np.ascontiguousarray(u16(comp).transpose(2, 0, 1)), compression=enums.Compression.raw)
with open(p("最终合成_分层.psd"), "wb") as fd: psd.write(fd)
cv2.imwrite(p("预览_图层2a_天空_无流星.jpg"), cv2.resize((np.clip(a[..., None] * g + (1 - a[..., None]) * sky, 0, 1) * 255).astype(np.uint8)[..., ::-1], (W // 3, H // 3), interpolation=cv2.INTER_AREA))
cv2.imwrite(p("预览_图层2b_流星.jpg"), cv2.resize((np.clip(met, 0, 1) * 255).astype(np.uint8)[..., ::-1], (W // 3, H // 3), interpolation=cv2.INTER_AREA))
