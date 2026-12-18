#!/usr/bin/env python3
"""Probe: map the 35 mm comet layer into the 50 mm upright frame and compare tail profiles."""
import json, os, sys, numpy as np, cv2, tifffile
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from combine_35_50 import solve_model, full_to_vec, vec_to_full, rot_about, mid_time
from comet_ephem import comet_radec
W_ = "/Volumes/My Passport 1/turkey2024/work"; S_ = "/Volumes/My Passport 1/turkey2024/solve"
OUT = sys.argv[1]
R35, L35 = solve_model(f"{S_}/WZP02545_solve.json"); R50, L50 = solve_model(f"{S_}/WZP02600_solve.json")
g35 = json.load(open(f"{W_}/a35/geometry.json")); g50 = json.load(open(f"{W_}/b50c/geometry.json"))
t35 = mid_time(g35, "WZP02545"); t50 = mid_time(g50, "WZP02600")
ra35, de35, *_ = comet_radec(t35); ra50, de50, *_ = comet_radec(t50)
c50 = tifffile.imread(f"{W_}/彗星图层检查_50mm/彗星图层_线性_32bit.tif").astype(np.float32)
r50 = tifffile.imread(f"{W_}/彗星图层检查_50mm/彗星图层_未去背景_线性_32bit.tif").astype(np.float32)
c35 = tifffile.imread(f"{W_}/彗星图层检查_35mm/彗星图层_线性_32bit.tif").astype(np.float32)
Hu, Wu = c50.shape[:2]; print("upright", c50.shape, c35.shape)
mapx = np.empty((Hu, Wu), np.float32); mapy = np.empty((Hu, Wu), np.float32); us = np.arange(Wu, dtype=np.float64)
for v0 in range(0, Hu, 256):
    vb = np.arange(v0, min(Hu, v0 + 256), dtype=np.float64); U, V = np.meshgrid(us, vb)
    xs = 6759 - V + 140; ys = U + 140
    w = full_to_vec(xs.ravel(), ys.ravel(), R50, L50)
    w = rot_about(w, ra50, de50, ra35 - ra50, de35 - de50)
    px, py = vec_to_full(w, R35, L35)
    mapx[v0:v0 + len(vb)] = (py - 140).reshape(U.shape); mapy[v0:v0 + len(vb)] = (6759 - (px - 140)).reshape(U.shape)
np.save(f"{OUT}/map35_in50_x.npy", mapx); np.save(f"{OUT}/map35_in50_y.npy", mapy)
m35 = cv2.remap(c35, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
tifffile.imwrite(f"{OUT}/c35_in50.tif", m35)
# head positions
def peak(x, u0, v0, r=60):
    L = cv2.GaussianBlur(x.mean(2), (0, 0), 3); sub = L[v0 - r:v0 + r, u0 - r:u0 + r]; j = np.unravel_index(np.argmax(sub), sub.shape)
    return u0 - r + j[1], v0 - r + j[0]
h50 = peak(c50, 1716, 3690); h35 = peak(m35, 1716, 3690); print("head 50", h50, "head 35 mapped", h35)
# tail direction in upright 50: tail goes up-left. measure via profile search
L50 = cv2.GaussianBlur(c50.mean(2), (0, 0), 4); L35 = cv2.GaussianBlur(m35.mean(2), (0, 0), 4); Lr = cv2.GaussianBlur(r50.mean(2), (0, 0), 4)
best = None
for ang in np.arange(-140, -80, 0.25):
    d = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))]); s = 0
    for t in range(300, 1500, 20):
        u, v = h50[0] + t * d[0], h50[1] + t * d[1]; s += L50[int(v), int(u)]
    if best is None or s > best[0]: best = (s, ang)
ang = best[1]; d = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))]); n = np.array([-d[1], d[0]]); print("tail angle upright", ang)
print(" t    layer50  raw50   35mapped  ratio50/35")
prof = []
for t in range(100, 3600, 100):
    vals = []
    for L in (L50, Lr, L35):
        sm = []
        for p in range(-40, 41, 4):
            u, v = h50[0] + t * d[0] + p * n[0], h50[1] + t * d[1] + p * n[1]
            if 0 <= u < Wu and 0 <= v < Hu: sm.append(L[int(v), int(u)])
        vals.append(np.median(sm) if sm else np.nan)
    prof.append((t, *vals)); print(f"{t:5d} {vals[0]:.5f} {vals[1]:.5f} {vals[2]:.5f} {vals[0]/max(vals[2],1e-9):.2f}")
json.dump({"h50": [float(v) for v in h50], "h35": [float(v) for v in h35], "ang": float(ang), "prof": [[float(v) for v in r] for r in prof]}, open(f"{OUT}/probe.json", "w"))
