# simplest ground stack: plain average of the RAW-developed frames (camera WB, linear, no flat, no rejection);
# frames where the camera moved (no match to the reference frame) are left out
import glob, sys, numpy as np, cv2, rawpy, tifffile
first, last, out = sys.argv[1], sys.argv[2], sys.argv[3]
ps = [p for p in sorted(glob.glob("/Volumes/My Passport 1/Photo/202601/A7C2/10051213/WZP0*.ARW")) if first <= p.split("/")[-1][:8] <= last]
def dev(p):
    with rawpy.imread(p) as r:
        return r.postprocess(gamma=(1, 1), no_auto_bright=True, output_bps=16, use_camera_wb=True, user_flip=0).astype(np.float32) / 65535
def feat(img):
    L = np.log(np.clip(cv2.resize(img.mean(2), None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA), 1e-5, None))
    L = L[L.shape[0] // 2:]                           # ground half only (stars move)
    return (L - cv2.GaussianBlur(L, (0, 0), 15)).astype(np.float32)
ref = dev(ps[len(ps) // 2]); fr = feat(ref); win = cv2.createHanningWindow(fr.shape[::-1], cv2.CV_32F)
acc = np.zeros_like(ref); used = []
for p in ps:
    im = dev(p); (dx, dy), c = cv2.phaseCorrelate(fr, feat(im), win)
    ok = c > 0.3 and abs(dx) < 1 and abs(dy) < 1
    print(p.split("/")[-1][:8], f"dx={dx*4:5.1f} dy={dy*4:5.1f} conf={c:.2f}", "used" if ok else "LEFT OUT (camera moved)")
    if ok: acc += im; used.append(p)
m = acc / len(used); print("averaged", len(used), "of", len(ps))
tifffile.imwrite(out + "_32bit完整版.tif", m.astype(np.float32), photometric="rgb")
tifffile.imwrite(out + "_16bit_PS版.tif", (np.clip(m / np.percentile(m, 99.9), 0, 1) * 65535 + .5).astype(np.uint16), photometric="rgb")
cv2.imwrite(out + ".jpg", (np.clip(m / np.percentile(m, 99.9), 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
