#!/usr/bin/env python3
"""
Self-calibration of a fixed-tripod camera from the stars (no calibration target):
focal length (px) + radial distortion k1, k2 (principal point = image centre).

Pairs of keyframes of one tripod segment are related by a pure rotation. With the wrong focal
length/distortion the rotation cannot map one star field onto the other everywhere, so fitting
shared intrinsics + one rotation per pair over many pairs (small and large separations) pins them down.
Check: the fitted rotation rate of the sky must be sidereal (15.041 deg/h).

Usage:  python calibrate_lens.py --work WORKDIR [--out lens.json]
"""
import argparse, json, math, os
from datetime import datetime

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot

import meteor_composite as mc


def proj(xy_b, Rab, f, k1, k2, cx, cy):
    mc.set_lens(k1, k2)
    return mc.to_pix((Rab @ mc.to_vec(xy_b, f, cx, cy).T).T, f, cx, cy)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True); ap.add_argument("--out", default=None)
    ap.add_argument("--gap", type=float, default=60)
    a = ap.parse_args()
    out = a.out or os.path.join(a.work, "lens.json")
    g = np.load(os.path.join(a.work, "geometry.npz"))
    R = dict(zip([str(x) for x in g["names"]], g["R"]))
    f0, cx, cy = float(g["f"]), float(g["cx"]), float(g["cy"])
    ex = json.load(open(os.path.join(a.work, "exif.json")))
    tt = lambda n: datetime.fromisoformat(ex[n][0]).timestamp()
    stars = {}
    for n in R:
        p = os.path.join(a.work, "cache", n + "_stars.npy")
        if os.path.exists(p):
            stars[n] = np.load(p)[:250, :2]
    keys = sorted(stars, key=tt)
    # segments of keyframes (same tripod pointing)
    segs, cur = [], [keys[0]]
    for p, q in zip(keys, keys[1:]):
        if tt(q) - tt(p) > 600 or abs(tt(q) - tt(p)) > 0 and False:
            segs.append(cur); cur = []
        cur.append(q)
    segs.append(cur)
    # split on the real re-pointing breaks (exif gaps)
    allnames = sorted(ex, key=tt)
    brk, last = set(), None
    for n in allnames:
        if last and tt(n) - tt(last) > a.gap: brk.add(n)
        last = n
    segs, cur = [], []
    for k in keys:
        if cur and any(tt(cur[-1]) < tt(b) <= tt(k) for b in brk):
            segs.append(cur); cur = []
        cur.append(k)
    segs.append(cur)
    segs = [s for s in segs if len(s) >= 4]
    print("segments:", [(s[0], s[-1], len(s)) for s in segs])

    f, k1, k2 = f0, 0.0, 0.0
    for stage, (sep, tol) in enumerate([(3, 25.0), (6, 12.0), (99, 6.0), (99, 3.0)]):
        pairs = []
        for s in segs:
            for i in range(len(s)):
                j = min(len(s) - 1, i + sep)
                if j > i and (stage < 2 or i % 2 == 0):
                    pairs.append((s[i], s[j]))
        data = []
        for A, B in pairs:
            Rab = R[A].T @ R[B]
            # re-estimate the pair rotation with current intrinsics via Kabsch on predicted matches
            pa, pb = stars[A], stars[B]
            tree = cKDTree(pa)
            for t in (tol * 2, tol):
                pred = proj(pb, Rab, f, k1, k2, cx, cy)
                d, j = tree.query(pred)
                ok = d < t
                if ok.sum() < 15: break
                mc.set_lens(k1, k2)
                Rab = mc.kabsch(mc.to_vec(pa[j[ok]], f, cx, cy), mc.to_vec(pb[ok], f, cx, cy))
            if ok.sum() >= 15:
                data.append((A, B, Rab, pa[j[ok]], pb[ok]))
        P = len(data)
        x0 = np.concatenate([[math.log(f), k1, k2]] + [Rot.from_matrix(d[2]).as_rotvec() for d in data])

        def resid(x):
            ff, kk1, kk2 = math.exp(x[0]), x[1], x[2]
            out = []
            for i, (_, _, _, ma, mb) in enumerate(data):
                Rab = Rot.from_rotvec(x[3 + 3 * i: 6 + 3 * i]).as_matrix()
                out.append((proj(mb, Rab, ff, kk1, kk2, cx, cy) - ma).ravel())
            return np.concatenate(out)
        r = least_squares(resid, x0, loss="soft_l1", f_scale=1.0, x_scale="jac", max_nfev=60)
        f, k1, k2 = math.exp(r.x[0]), r.x[1], r.x[2]
        res = resid(r.x).reshape(-1, 2); e = np.hypot(res[:, 0], res[:, 1])
        print(f"stage {stage}: {P} pairs, {len(e)} matches, f={f:.1f}px k1={k1:+.4f} k2={k2:+.4f}, "
              f"median err {np.median(e):.2f}px, 90% {np.percentile(e, 90):.2f}px")

    # sidereal check: rotation angle per second for each pair
    rates = []
    for i, (A, B, *_ ) in enumerate(data):
        ang = np.linalg.norm(r.x[3 + 3 * i: 6 + 3 * i]); dt = tt(B) - tt(A)
        if dt > 600: rates.append(math.degrees(ang) / dt * 3600)
    print(f"sky rotation rate from pairs: median {np.median(rates):.3f} deg/h (sidereal 15.041), n={len(rates)}")
    json.dump(dict(focal_px=f, k1=k1, k2=k2, cx=cx, cy=cy, sidereal_check_deg_per_h=float(np.median(rates)),
                   median_err_px=float(np.median(e))), open(out, "w"), indent=1)
    print("->", out)


if __name__ == "__main__":
    main()
