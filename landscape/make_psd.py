# layers saved by compose_v3.py (FINAL=1) -> jpg, 16-bit tif, 32-bit tif and a layered 16-bit PSD
import sys, numpy as np, cv2, tifffile
from pytoshop.user import nested_layers as nl
from pytoshop import enums
IN, OUT = sys.argv[1], sys.argv[2]
ld = lambda n: np.load(IN + "_L_" + n + ".npy")
comp = ld("comp"); H, W = comp.shape[:2]; u16 = lambda x: (np.clip(x, 0, 1) * 65535 + .5).astype(np.uint16)
cv2.imwrite(OUT + ".jpg", (comp * 255 + .5).astype(np.uint8)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
tifffile.imwrite(OUT + "_16bit_PS版.tif", u16(comp), photometric="rgb", compression="zlib")
tifffile.imwrite(OUT + "_32bit完整版.tif", comp.astype(np.float32), photometric="rgb")
def layer(name, rgb, alpha=None, visible=True):
    ch = {i: u16(rgb[..., i]) for i in range(3)}
    ch[-1] = u16(alpha) if alpha is not None else np.full((H, W), 65535, np.uint16)   # explicit alpha (pytoshop + numpy 2)
    return nl.Image(name=name, visible=visible, opacity=255, blend_mode=enums.BlendMode.normal, top=0, left=0, bottom=H, right=W, channels=ch)
g = ld("ground"); a = ld("alpha")
layers = [layer("地景_已抠好(透明底)", g, a), layer("地景_完整未抠(备用)", g, None, False),
          layer("天空_近地平线星光渐淡+地平线光", ld("sky")), layer("天空_原样(只扩展画布)", ld("sky0"))]      # top -> bottom
psd = nl.nested_layers_to_psd(layers, color_mode=enums.ColorMode.rgb, depth=enums.ColorDepth.depth16, size=(W, H), compression=enums.Compression.raw)
from pytoshop import image_data
psd.image_data = image_data.ImageData(channels=np.ascontiguousarray(u16(comp).transpose(2, 0, 1)), compression=enums.Compression.raw)   # merged preview
with open(OUT + "_分层.psd", "wb") as fd: psd.write(fd)
print("written", OUT, W, H)
