"""For the early big-mountain cameras: at which time T does the View 2 sky (crop) fill their sky best?"""
import json, sys
from datetime import datetime, timedelta
import cv2, numpy as np
from scipy.spatial.transform import Rotation as Rot
sys.path.insert(0, sys.argv[1])
import meteor_composite as mc
from meteor_layer import pix_map

M = "/data/meteor_work"
cv = json.load(open(M + "/sky_tmp_nikon_0242_0404/canvas.json")); L = cv["lens"]
g = np.load(M + "/claude_nikon_composite/geometry.npz"); names = [str(x) for x in g["names"]]; R = dict(zip(names, g["R"]))
ex = json.load(open(M + "/claude_nikon_composite/exif.json"))
F, CX, CY = 2 * L["focal_px"], 2 * L["cx"] + 0.5, 2 * L["cy"] + 0.5
mc.set_lens(L["k1"], L["k2"])
t = lambda n: datetime.fromisoformat(ex[n][0])
out = {}
for a, b in [("NKO_5401", "NKO_6035"), ("NKO_6060", "NKO_6357"), ("NKO_6359", "NKO_6631")]:
    k = [x for x in names if a <= x <= b]
    k0, k1 = k[0], k[-1]
    rel = Rot.from_matrix(R[k1] @ R[k0].T); rv = rel.as_rotvec(); dt = (t(k1) - t(k0)).total_seconds()
    rate = np.degrees(np.linalg.norm(rv)) / dt * 3600
    sky = cv2.resize(cv2.imread(f"{M}/claude_nikon_composite/time_match/skymask_{a}_{b}.png", 0), (754, 503)) > 127
    best = []
    T = datetime(2025, 12, 13, 21, 0)
    while T <= datetime(2025, 12, 14, 6, 0):
        RT = Rot.from_rotvec(rv * (T - t(k0)).total_seconds() / dt).as_matrix() @ R[k0]
        mx, my = pix_map(R[cv["ref"]], RT, 0, 0, 6034, 4028, F, CX, CY, step=8)
        mx, my = mx[::8, ::8][:503, :754], my[::8, ::8][:503, :754]
        inc = (mx + 229 >= 0) & (mx + 229 < 6750) & (my >= 0) & (my < 4028)
        cov = (inc & sky).sum() / sky.sum()
        best.append((T.strftime("%H:%M"), round(100 * cov, 1)))
        T += timedelta(minutes=15)
    print(a, b, "sidereal rate check %.2f deg/h" % rate)
    print("   ", [x for x in best if x[1] > 30])
