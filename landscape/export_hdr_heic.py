# HDR version of a finished (SDR, 16-bit) picture for iPhone / iPad / Mac HDR screens: 10-bit HEIC, BT.2100 PQ.
# The picture itself is unchanged up to encoded 0.6; above that the highlights (meteor cores, bright stars) are expanded
# smoothly up to HEADROOM x SDR white.  This is an expansion of the graded SDR picture, not recovered sensor data.
# usage: export_hdr_heic.py IN.psd|IN.tif OUT.heic [HEADROOM=4]       needs the compiled tools/hdr_heic.m (HDRBIN env)
import sys, os, subprocess, tempfile, numpy as np
src, out = sys.argv[1:3]; H = float(sys.argv[3]) if len(sys.argv) > 3 else 4.0
if src.lower().endswith((".psd", ".psb")):
    from psd_tools import PSDImage
    x = PSDImage.open(src).numpy()[..., :3].astype(np.float32)          # the merged picture saved in the PSD
else:
    import tifffile; t = tifffile.imread(src)[..., :3]; x = t.astype(np.float32) / (65535 if t.dtype == np.uint16 else 1)
x = np.clip(x, 0, 1); Yd = x @ np.array([0.2126, 0.7152, 0.0722], np.float32)
lin = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)
s = np.clip((Yd - 0.6) / 0.4, 0, 1); s = s * s * (3 - 2 * s); lin *= (1 + (H - 1) * s)[..., None]
print("pixels brighter than SDR white: %.3f%%, max %.2f x" % (100 * float((lin.max(2) > 1).mean()), float(lin.max())))
h, w = lin.shape[:2]; raw = os.path.join(tempfile.gettempdir(), "hdr_%d.raw" % os.getpid())
np.dstack([lin, np.ones((h, w), np.float32)]).tofile(raw)
subprocess.run([os.environ.get("HDRBIN", "hdr_heic"), raw, str(w), str(h), out], check=True); os.remove(raw)
