"""Preview: the Sony stack re-projected to other reference times (sky moves, ground fixed) + its landscape layer."""
import json, sys
from datetime import datetime
import cv2, numpy as np
sys.path.insert(0, sys.argv[1])
import meteor_composite as mc
from meteor_layer import pix_map
M = "/data/meteor_work"; S = M + "/claude_sony"; SP = "/data/meteor_work/scratch/"
seg, sky_jpg, land_png, grp, tmp = sys.argv[2:7]; times = sys.argv[7:]
cv = json.load(open(f"{S}/sky/{tmp}/canvas.json")); L = cv["lens"]
g = np.load(f"{S}/{grp}/geometry.npz"); R = dict(zip([str(x) for x in g["names"]], g["R"]))
ex = json.load(open(f"{S}/{grp}/exif.json"))
F, CX, CY = 2 * L["focal_px"], 2 * L["cx"] + 0.5, 2 * L["cy"] + 0.5
mc.set_lens(L["k1"], L["k2"])
lo, hi = seg.split(":")
keys = [n for n in sorted(R) if lo <= n <= hi]
sky = cv2.imread(sky_jpg); H, W = sky.shape[:2]
land = cv2.imread(land_png, cv2.IMREAD_UNCHANGED).astype(np.float32) / 65535
la = land[..., 3:4]; lrgb = land[..., :3]
small = lambda im: cv2.resize(im, (1000, int(1000 * H / W)), interpolation=cv2.INTER_AREA)
skyf = sky.astype(np.float32) / 255
out = []
for hhmm in times:
    tt = datetime.fromisoformat(ex[keys[0]][0]).replace(hour=int(hhmm[:2]), minute=int(hhmm[2:]))
    if tt < datetime.fromisoformat(ex[keys[0]][0]) - (datetime.fromisoformat(ex[keys[0]][0]) - datetime.fromisoformat(ex[keys[0]][0])) and int(hhmm[:2]) < 12:
        pass
    k = min(keys, key=lambda n: abs((datetime.fromisoformat(ex[n][0]) - tt).total_seconds() % 86400 if False else abs((datetime.fromisoformat(ex[n][0]).hour * 60 + datetime.fromisoformat(ex[n][0]).minute) - (int(hhmm[:2]) * 60 + int(hhmm[2:])))))
    mx, my = pix_map(R[cv["ref"]], R[k], 0, 0, W, H, F, CX, CY, step=16)
    s = cv2.remap(skyf, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0.25, 0.12, 0.12))
    comp = s * (1 - la) + lrgb * la
    im = small((np.clip(comp, 0, 1) * 255).astype(np.uint8))
    cv2.putText(im, f"ref {k} {ex[k][0][11:16]}", (15, 40), 0, 1.1, (255, 255, 255), 2, cv2.LINE_AA)
    out.append(im)
rows = [np.hstack(out[i:i + 2]) if i + 1 < len(out) else np.hstack([out[i], np.zeros_like(out[i])]) for i in range(0, len(out), 2)]
cv2.imwrite(SP + f"refchoice_{tmp}.jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
