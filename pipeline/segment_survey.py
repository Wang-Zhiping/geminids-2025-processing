#!/usr/bin/env python3
"""
Rank the continuous segments of a fixed-tripod night as sky-background candidates:
  * how high a chosen object (e.g. Orion / M42) stands above the skyline
  * how much of the frame is sky
  * whether the meteor radiant is in the frame, and how high
  * how many of the (star-aligned) meteors would land in that segment's sky

Needs the outputs of meteor_composite.py (geometry.npz, exif.json, cache/).

Usage:
  python segment_survey.py --work WORKDIR --dirs D1 D2 .. --mark-frame NKO_5726 --mark-xy 2102 1649 --mark-name M42
"""
import argparse, glob, json, math, os
from datetime import datetime
from statistics import mode

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as Rot, Slerp

from meteor_composite import to_vec, to_pix
from sky_background_preview import sky_mask_from_motion


def radiant_from_cache(work, R, meteors, f, cx, cy):
    normals, w = [], []
    for n in meteors:
        L = np.load(os.path.join(work, "cache", n + "_layer.npz"))
        for sk in json.loads(str(L["streaks"])):
            v = (R[n] @ to_vec(np.array([sk["p1"], sk["p2"]]), f, cx, cy).T).T
            c = np.cross(v[0], v[1]); normals.append(c / np.linalg.norm(c)); w.append(math.sqrt(sk["length"]))
    N = np.array(normals); w = np.array(w)
    _, ev = np.linalg.eigh((N * w[:, None]).T @ N)
    r = ev[:, 0]
    mids = []
    for n in meteors:
        L = np.load(os.path.join(work, "cache", n + "_layer.npz"))
        for sk in json.loads(str(L["streaks"])):
            mids.append((R[n] @ to_vec(np.array([sk["p1"]]), f, cx, cy).T).T[0])
    if r @ np.mean(mids, 0) < 0:
        r = -r
    return r, mids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True); ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--mark-frame", required=True); ap.add_argument("--mark-xy", nargs=2, type=float, required=True)
    ap.add_argument("--mark-name", default="target"); ap.add_argument("--min-frames", type=int, default=40)
    ap.add_argument("--gap", type=float, default=60)
    a = ap.parse_args()
    files = sorted({f for d in a.dirs for f in glob.glob(os.path.join(d, "*.NEF"))}, key=os.path.basename)
    name = lambda p: os.path.splitext(os.path.basename(p))[0]
    ex = json.load(open(os.path.join(a.work, "exif.json")))
    g = np.load(os.path.join(a.work, "geometry.npz"))
    R = dict(zip([str(x) for x in g["names"]], g["R"]))
    f, cx, cy, W, H = float(g["f"]), float(g["cx"]), float(g["cy"]), int(g["W"]), int(g["H"])
    meteors = [str(x) for x in g["meteors"]]
    tt = lambda n: datetime.fromisoformat(ex[n][0]).timestamp()
    e0 = mode(ex[name(p)][2] for p in files)

    # segments
    segs, cur = [], [files[0]]
    for p, q in zip(files, files[1:]):
        if tt(name(q)) - tt(name(p)) > a.gap:
            segs.append(cur); cur = []
        cur.append(q)
    segs.append(cur)
    segs = [[p for p in s if ex[name(p)][2] == e0] for s in segs]
    segs = [s for s in segs if len(s) >= a.min_frames]

    s_mark = R[a.mark_frame] @ to_vec(np.array([a.mark_xy]), f, cx, cy)[0]
    s_rad, mids = radiant_from_cache(a.work, R, meteors, f, cx, cy)

    rows, tiles = [], []
    for s in segs:
        names = [name(p) for p in s]
        keys = sorted([n for n in R if names[0] <= n <= names[-1]], key=tt)
        if len(keys) < 2:
            continue
        sl = Slerp([tt(n) for n in keys], Rot.from_matrix(np.stack([R[n] for n in keys])))
        mid = names[len(names) // 2]
        Rm = sl([np.clip(tt(mid), tt(keys[0]), tt(keys[-1]))]).as_matrix()[0]
        sky, _ = sky_mask_from_motion(s, (H, W), n=30)
        ridge = np.array([np.nonzero(sky[:, x])[0].max() if sky[:, x].any() else 0 for x in range(W)])

        def where(sv):
            v = Rm.T @ sv
            if v[2] <= 0:
                return None, None, "behind camera"
            x, y = to_pix(v[None], f, cx, cy)[0]
            if not (0 <= x < W and 0 <= y < H):
                return (x, y), None, "outside frame"
            h = (ridge[int(x)] - y) / f * 180 / math.pi
            return (x, y), h, "in sky" if h > 0 else "behind ground"
        pm, hm, sm = where(s_mark); pr, hr, sr = where(s_rad)
        inside = 0
        for v in mids:
            u = Rm.T @ v
            if u[2] > 0:
                x, y = to_pix(u[None], f, cx, cy)[0]
                if 0 <= x < W and 0 <= y < H and sky[int(y), int(x)]:
                    inside += 1
        nmet = sum(names[0] <= m <= names[-1] for m in meteors)
        rows.append(dict(first=names[0], last=names[-1], start=ex[names[0]][0][11:16], end=ex[names[-1]][0][11:16],
                         frames=len(s), sky_pct=round(sky.mean() * 100), mark=sm,
                         mark_above_ridge_deg=None if hm is None else round(hm, 1), radiant=sr,
                         radiant_above_ridge_deg=None if hr is None else round(hr, 1),
                         meteors_shot_here=nmet, meteor_starts_in_this_sky=inside, of=len(mids)))
        # tile
        import rawpy
        with rawpy.imread(s[len(s) // 2]) as r:
            th = r.extract_thumb()
        t = cv2.imdecode(np.frombuffer(th.data, np.uint8), cv2.IMREAD_COLOR)
        sc = 480 / t.shape[1]; t = cv2.resize(t, (480, int(t.shape[0] * sc)))
        t = cv2.convertScaleAbs(t, alpha=2.2)
        k = 480 / W
        pts = np.array([[x * k, ridge[x] * t.shape[0] / H] for x in range(0, W, 8)], np.int32)
        cv2.polylines(t, [pts], False, (255, 255, 255), 1)
        for p_, col, lab in ((pm, (0, 255, 255), a.mark_name), (pr, (0, 255, 0), "radiant")):
            if p_ is not None:
                q = (int(np.clip(p_[0] * k, 4, 475)), int(np.clip(p_[1] * t.shape[0] / H, 10, t.shape[0] - 4)))
                cv2.drawMarker(t, q, col, cv2.MARKER_CROSS if 0 <= p_[0] < W and 0 <= p_[1] < H else cv2.MARKER_TRIANGLE_UP, 18, 2)
                cv2.putText(t, lab, (q[0] + 6, q[1] + 4), 0, 0.45, col, 1)
        cv2.putText(t, f"{rows[-1]['start']}-{rows[-1]['end']}  {names[0]}  sky {rows[-1]['sky_pct']}%", (5, 16), 0, 0.5, (0, 200, 255), 1)
        tiles.append(t)
    h = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
    while len(tiles) % 3: tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)])
    out = os.path.join(a.work, "segment_survey"); os.makedirs(out, exist_ok=True)
    cv2.imwrite(os.path.join(out, "segments.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    import csv
    with open(os.path.join(out, "segments.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
