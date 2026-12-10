# every layer of a compose_v3.py (FINAL=1) result as separate TIFFs, for stacking by hand in Photoshop
# usage: export_layers.py IN_PREFIX OUT_DIR
import sys, os, numpy as np, tifffile
IN, OUT = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True)
ld = lambda n: np.load(IN + "_L_" + n + ".npy"); u16 = lambda x: (np.clip(x, 0, 1) * 65535 + .5).astype(np.uint16)
w16 = lambda n, x, **k: tifffile.imwrite(os.path.join(OUT, n), x, compression="zlib", **k)
a = ld("alpha"); g = ld("ground")
w16("图层1_天空_原样只扩展画布_16bit.tif", u16(ld("sky0")), photometric="rgb")
s = ld("sky"); w16("图层2_天空_近地平线星光渐淡+地平线光_16bit.tif", u16(s), photometric="rgb")
tifffile.imwrite(os.path.join(OUT, "图层2_天空_近地平线星光渐淡+地平线光_32bit.tif"), s.astype(np.float32), photometric="rgb"); del s
w16("图层3_地景_完整未抠_16bit.tif", u16(g), photometric="rgb")
tifffile.imwrite(os.path.join(OUT, "图层3_地景_完整未抠_32bit.tif"), g.astype(np.float32), photometric="rgb")
w16("图层4_地景_已抠好_透明底_16bit.tif", np.dstack([u16(g), u16(a)]), photometric="rgb", extrasamples=["unassalpha"])
w16("图层5_地景蒙版_白=山_16bit.tif", u16(a), photometric="minisblack")
c = ld("comp"); chk = a[..., None] * g + (1 - a[..., None]) * ld("sky"); print(OUT, c.shape, "layers 4 over 2 vs final, max diff:", float(np.abs(chk - c).max()))
