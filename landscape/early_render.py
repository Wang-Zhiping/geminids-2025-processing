"""Preview: View 2 sky (+meteors) placed into an early landscape camera at time T (level horizon)."""
import json, os, sys
from datetime import datetime
import cv2, numpy as np
from scipy.spatial.transform import Rotation as Rot
sys.path.insert(0, sys.argv[1])
import meteor_composite as mc
from meteor_layer import pix_map, remap3
from landscape_stack import raw_info
from sky_stack import develop, _cached

M = "/data/meteor_work"; S = "/data/meteor_work/scratch"
cv = json.load(open(M + "/sky_tmp_nikon_0242_0404/canvas.json")); L = cv["lens"]
g = np.load(M + "/claude_nikon_composite/geometry.npz"); names = [str(x) for x in g["names"]]; R = dict(zip(names, g["R"]))
ex = json.load(open(M + "/claude_nikon_composite/exif.json"))
F, CX, CY = 2 * L["focal_px"], 2 * L["cx"] + 0.5, 2 * L["cy"] + 0.5
t = lambda n: datetime.fromisoformat(ex[n][0])
sky = cv2.imread(M + "/output/尼康_View2加宽_版本对比/7_预览_天景5b中度缩星+流星.jpg")[..., ::-1].astype(np.float32) / 255
hot, flat = _cached(M + "/calibration/hotmap_nikon.npy"), _cached(M + "/calibration/flat_nikon.npy")
for spec in sys.argv[2:]:
    a, b, hhmm, frame = spec.split(":")
    k = [x for x in names if a <= x <= b]; k0, k1 = k[0], k[-1]
    rv = Rot.from_matrix(R[k1] @ R[k0].T).as_rotvec(); dt = (t(k1) - t(k0)).total_seconds()
    day = 13 if int(hhmm[:2]) >= 12 else 14
    T = datetime(2025, 12, day, int(hhmm[:2]), int(hhmm[2:]))
    RT = Rot.from_rotvec(rv * (T - t(k0)).total_seconds() / dt).as_matrix() @ R[k0]
    mc.set_lens(L["k1"], L["k2"])
    mx, my = pix_map(R[cv["ref"]], RT, 0, 0, 6034, 4028, F, CX, CY)
    s = remap3(sky, mx + 229, my, cv2.INTER_LINEAR)
    s = np.nan_to_num(s, nan=0.12)
    inc = (mx + 229 >= 0) & (mx + 229 < 6750) & (my >= 0) & (my < 4028)
    s[~inc] = 0.12
    p = next(q for q in [M + "/raw/610ND600/" + frame + ".NEF"] + [f"/data/raw/D600/DCIM/{d}/{frame}.NEF" for d in ("609ND600", "610ND600", "611ND600")] if os.path.exists(q))
    img, _ = develop(p, raw_info(p), hot, flat)
    m = cv2.resize(cv2.imread(f"{M}/claude_nikon_composite/time_match/skymask_{a}_{b}.png", 0), (6034, 4028)).astype(np.float32) / 255
    gnd = m < 0.5
    gp = img[gnd]; bp = np.percentile(gp, 0.5, 0); Lg = (gp - bp).sum(1)
    snow = gp[Lg >= np.percentile(Lg, 98)] - bp; wb = snow.mean() / snow.mean(0)
    x = np.clip((img - bp) * wb, 0, None); top = np.percentile(x[gnd].mean(1), 99.5); kk = 8
    look = np.arcsinh(kk * x / (top * kk / np.sinh(0.85 * np.arcsinh(kk)))) / np.arcsinh(kk)
    al = cv2.GaussianBlur(gnd.astype(np.float32), (0, 0), 4)[..., None]
    comp = np.clip(s * (1 - al) + np.clip(look, 0, 1) * al, 0, 1)
    o = (comp * 255).astype(np.uint8)[..., ::-1].copy()
    cv2.putText(o, f"camera {a}-{b}, sky placed at {hhmm[:2]}:{hhmm[2:]}  (grey = no View 2 data)", (40, 130), 0, 3, (255, 255, 255), 6, cv2.LINE_AA)
    cv2.imwrite(f"{S}/early_{a}_{hhmm}.jpg", cv2.resize(o, (1800, 1202), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(spec, "sky covered %.1f%%" % (100 * (inc & ~gnd).sum() / (~gnd).sum()), flush=True)
