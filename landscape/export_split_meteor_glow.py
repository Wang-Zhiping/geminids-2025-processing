# split the canvas meteor layer (图层2b) in two Linear-Dodge layers that still add up to it exactly.
# usage: export_split_meteor_glow.py IN_PREFIX OUT_DIR SKY_NOMET MID FULL NAME_A NAME_B [T3NPZ GLOWLAYER]
#   sky frame pictures: SKY_NOMET <= MID <= FULL ; part A = MID - SKY_NOMET, part B = FULL - MID.
#   With T3NPZ + GLOWLAYER, MID is computed: FULL with the Linear-Dodge glow layer taken out under the PS top curve T3 (MID arg ignored).
import sys, os, numpy as np, tifffile, cv2
from pytoshop.user import nested_layers as nl
from pytoshop import enums, image_data
IN, OUT, fS, fM, fF, NA, NB = sys.argv[1:8]; rd = lambda p: tifffile.imread(p)[..., :3].astype(np.float32) / 65535; p = lambda n: os.path.join(OUT, n)
S = rd(fS); F = rd(fF)
if len(sys.argv) > 8:
    z = np.load(sys.argv[8]); kn, t3 = z["kn"], z["t3"]; g = rd(sys.argv[9])
    Mi = np.interp(np.clip(np.interp(F, t3, kn) - g, 0, 1), kn, t3).astype(np.float32); del g
else: Mi = rd(fM)
Mi = np.clip(Mi, S, F); tot = F - S; r = np.where(tot > 1e-4, (F - Mi) / np.maximum(tot, 1e-4), 0).astype(np.float32); del S, F, Mi, tot   # share of part B
met = tifffile.imread(p("图层2b_流星_黑底_线性减淡(添加)_32bit.tif")); H, W = met.shape[:2]
R = np.zeros_like(met); h, w = min(H, r.shape[0]), min(W, r.shape[1]); R[:h, :w] = r[:h, :w]; del r
R[h:] = R[h - 1:h] if h < H else 0                                   # below the sky frame (extended canvas): same share as the last row
B = met * R; A = met - B; del R
u16 = lambda x: (np.clip(x, 0, 1) * 65535 + .5).astype(np.uint16)
for n, x in ((NA, A), (NB, B)):
    tifffile.imwrite(p(n + "_16bit.tif"), u16(x), photometric="rgb", compression="zlib"); tifffile.imwrite(p(n + "_32bit.tif"), x, photometric="rgb")
    cv2.imwrite(p("预览_" + n + ".jpg"), cv2.resize((np.clip(x, 0, 1) * 255).astype(np.uint8)[..., ::-1], (W // 3, H // 3), interpolation=cv2.INTER_AREA))
    print(n, "max %.3f  px>0.01: %d" % (x.max(), int((x.max(2) > 0.01).sum())))
ld = lambda n: np.load(IN + "_L_" + n + ".npy"); g = ld("ground"); a = ld("alpha"); comp = ld("comp"); sky = tifffile.imread(p("图层2a_天空_无流星_32bit.tif"))
print("all layers vs final: max diff %.2e" % np.abs(a[..., None] * g + (1 - a[..., None]) * (sky + A + B) - comp).max())
def layer(name, rgb, alpha=None, visible=True, mode=enums.BlendMode.normal):
    ch = {i: u16(rgb[..., i]) for i in range(3)}; ch[-1] = u16(alpha) if alpha is not None else np.full((H, W), 65535, np.uint16)
    return nl.Image(name=name, visible=visible, opacity=255, blend_mode=mode, top=0, left=0, bottom=H, right=W, channels=ch)
LD = enums.BlendMode.linear_dodge
layers = [layer("地景_已抠好(透明底)", g, a), layer("地景_完整未抠(备用)", g, None, False), layer(NB.split("_", 1)[1] + "(线性减淡)", B, None, True, LD),
          layer(NA.split("_", 1)[1] + "(线性减淡)", A, None, True, LD), layer("天空_无流星", sky)]
psd = nl.nested_layers_to_psd(layers, color_mode=enums.ColorMode.rgb, depth=enums.ColorDepth.depth16, size=(W, H), compression=enums.Compression.raw)
psd.image_data = image_data.ImageData(channels=np.ascontiguousarray(u16(comp).transpose(2, 0, 1)), compression=enums.Compression.raw)
with open(p("最终合成_分层.psd"), "wb") as fd: psd.write(fd)
