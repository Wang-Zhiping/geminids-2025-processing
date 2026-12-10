#!/usr/bin/env python3
"""
For a fixed camera (one tripod segment = one landscape), find the moments of the night when its sky
would be physically correct AND covered by stacked data from any segment.

  * the celestial pole and the sidereal rate are measured from the star-aligned rotations of the
    landscape segment itself (camera fixed, sky turns about the pole)
  * camera orientation at any time T:  R(T) = Rot(pole, rate * (T - t_ref)) @ R(t_ref)
  * for each T: where a marked object (e.g. M42) sits, its height above the skyline, and which part of
    the landscape's sky is seen by frames of any segment (= can be filled with real stacked sky)
  * renders quick previews for chosen times: sky = star-aligned mean of keyframes, ground = landscape

Usage:
  python landscape_time_match.py --work WORKDIR --dirs D1 D2 .. --land NKO_5401:NKO_6035 --ref NKO_5726 \
      --segments NKO_6060:NKO_6357 ... --mark-frame NKO_5726 --mark-xy 2102 1654 [--render 00:00 01:00]
"""
import argparse, glob, json, math, os
from datetime import datetime, timedelta
from statistics import mode

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as Rot

from meteor_composite import decode, to_vec, to_pix
from sky_background_preview import sky_mask_from_motion


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True); ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--land", required=True); ap.add_argument("--ref", required=True)
    ap.add_argument("--segments", nargs="+", required=True)
    ap.add_argument("--mark-frame", required=True); ap.add_argument("--mark-xy", nargs=2, type=float, required=True)
    ap.add_argument("--render", nargs="*", default=[])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(a.work, "time_match"); os.makedirs(out, exist_ok=True)

    files = sorted({f for d in a.dirs for f in glob.glob(os.path.join(d, "*.NEF"))}, key=os.path.basename)
    name = lambda p: os.path.splitext(os.path.basename(p))[0]
    path = {name(p): p for p in files}
    ex = json.load(open(os.path.join(a.work, "exif.json")))
    tt = lambda n: datetime.fromisoformat(ex[n][0])
    g = np.load(os.path.join(a.work, "geometry.npz"))
    R = dict(zip([str(x) for x in g["names"]], g["R"]))
    f, cx, cy, W, H = float(g["f"]), float(g["cx"]), float(g["cy"]), int(g["W"]), int(g["H"])
    meteors = set(str(x) for x in g["meteors"])
    e0 = mode(v[2] for v in ex.values())

    # sky masks (cached)
    segs = [tuple(s.split(":")) for s in [a.land] + a.segments]
    masks = {}
    for lo, hi in segs:
        mp = os.path.join(out, f"skymask_{lo}_{hi}.png")
        if os.path.exists(mp):
            masks[(lo, hi)] = cv2.imread(mp, 0) > 0
        else:
            sp = [p for p in files if lo <= name(p) <= hi and ex[name(p)][2] == e0]
            masks[(lo, hi)] = sky_mask_from_motion(sp, (H, W), n=40)[0]
            cv2.imwrite(mp, masks[(lo, hi)].astype(np.uint8) * 255)
    land = segs[0]; lsky = masks[land]
    ridge = np.array([np.nonzero(lsky[:, x])[0].max() if lsky[:, x].any() else 0 for x in range(W)])

    # pole + rate from the landscape segment's own keyframes
    lk = sorted([n for n in R if land[0] <= n <= land[1]], key=tt)
    k0, k1 = lk[0], lk[-1]
    rv = Rot.from_matrix(R[k1] @ R[k0].T).as_rotvec()
    dt = (tt(k1) - tt(k0)).total_seconds()
    pole = rv / np.linalg.norm(rv); rate = np.linalg.norm(rv) / dt
    print(f"pole from {k0}->{k1}: rate {math.degrees(rate) * 3600:.3f} deg/h (sidereal 15.041)")
    resid = []
    for n in lk:
        Rp = Rot.from_rotvec(pole * rate * (tt(n) - tt(k0)).total_seconds()).as_matrix() @ R[k0]
        resid.append(math.degrees(Rot.from_matrix(Rp @ R[n].T).magnitude()) * 3600)
    print(f"model check on {len(lk)} keyframes: max deviation {max(resid):.0f} arcsec")
    Rref = R[a.ref]; tref = tt(a.ref)
    cam = lambda T: Rot.from_rotvec(pole * rate * (T - tref).total_seconds()).as_matrix() @ Rref

    s_mark = R[a.mark_frame] @ to_vec(np.array([a.mark_xy]), f, cx, cy)[0]
    keys = [(n, s) for s in segs for n in R if s[0] <= n <= s[1] and n not in meteors]
    step = 24
    gy, gx = np.mgrid[0:H:step, 0:W:step]
    insky = lsky[gy, gx].ravel()
    vpix = to_vec(np.column_stack([gx.ravel(), gy.ravel()]).astype(float), f, cx, cy)[insky]

    rows = []
    T = datetime.fromisoformat(ex[name(files[0])][0]).replace(minute=0, second=0)
    Tend = datetime.fromisoformat(ex[name(files[-1])][0]) + timedelta(hours=1)
    while T <= Tend:
        Rc = cam(T)
        v = Rc.T @ s_mark
        if v[2] > 0:
            x, y = to_pix(v[None], f, cx, cy)[0]
            inf = 0 <= x < W and 0 <= y < H
            h = (ridge[int(x)] - y) / f * 57.2958 if inf else None
        else:
            x = y = h = None; inf = False
        s = (Rc @ vpix.T).T
        cnt = np.zeros(len(s))
        for n, sg in keys:
            u = (R[n].T @ s.T).T
            p = to_pix(np.where(u[:, 2:3] > 0, u, 1), f, cx, cy)
            ok = (u[:, 2] > 0) & (p[:, 0] >= 0) & (p[:, 0] < W - 1) & (p[:, 1] >= 0) & (p[:, 1] < H - 1)
            hit = np.zeros(len(s), bool)
            hit[ok] = masks[sg][p[ok, 1].astype(int), p[ok, 0].astype(int)]
            cnt += hit
        rows.append(dict(time=T.strftime("%H:%M"), orion="in sky" if inf and h and h > 0 else
                         "behind ground" if inf else "outside frame",
                         orion_above_ridge_deg=None if h is None else round(h, 1),
                         sky_with_data_pct=round(100 * (cnt > 0).mean()),
                         sky_with_ge3_frames_pct=round(100 * (cnt >= 3).mean())))
        print(rows[-1])
        T += timedelta(minutes=30)
    import csv
    with open(os.path.join(out, "time_match.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    # previews
    if a.render:
        gr = np.zeros((H, W, 3)); nn = 0
        for n in [k for k in lk][::2][:12]:
            rgb = decode(path[n]); gr += rgb; nn += 1
        gr /= nn
        for c in range(3):
            gr[..., c] -= np.median(gr[..., c][lsky])
        gyf, gxf = np.mgrid[0:H, 0:W]
        vall = to_vec(np.column_stack([gxf.ravel(), gyf.ravel()]).astype(float), f, cx, cy)
    for ts in a.render:
        hh, mm = map(int, ts.split(":"))
        T = tref.replace(hour=hh, minute=mm)
        if T < tref - timedelta(hours=12): T += timedelta(days=1)
        if T > tref + timedelta(hours=12): T -= timedelta(days=1)
        Rc = cam(T); s = (Rc @ vall.T).T
        acc = np.zeros((H, W, 3)); ws = np.zeros((H, W))
        use = []
        for n, sg in keys:
            c = R[n] @ np.array([0, 0, 1.0])
            if (Rc.T @ c)[2] > math.cos(math.radians(45)):
                use.append((n, sg))
        use = sorted(use, key=lambda k: abs((tt(k[0]) - T).total_seconds()))[:16]
        for n, sg in use:
            rgb = decode(path[n])
            for c in range(3):
                rgb[..., c] -= np.median(rgb[..., c][masks[sg]])
            u = (R[n].T @ s.T).T
            p = to_pix(np.where(u[:, 2:3] > 0, u, 1), f, cx, cy)
            mx = np.where(u[:, 2] > 0, p[:, 0], -1).reshape(H, W).astype(np.float32)
            my = np.where(u[:, 2] > 0, p[:, 1], -1).reshape(H, W).astype(np.float32)
            img = cv2.remap(rgb.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderValue=0)
            m = cv2.remap(masks[sg].astype(np.float32), mx, my, cv2.INTER_NEAREST, borderValue=0)
            m = cv2.erode(m, np.ones((5, 5), np.uint8))
            acc += img * m[..., None]; ws += m
        sky = acc / np.maximum(ws, 1)[..., None]
        comp = np.where(lsky[..., None], sky, gr)
        comp[lsky & (ws == 0)] = 0
        d = np.zeros_like(comp)
        sel = lsky & (ws > 0)
        for c in range(3):
            ch = comp[..., c]; mad = np.median(np.abs(ch[sel] - np.median(ch[sel]))) + 1e-9
            d[..., c] = ch / mad
        d = np.arcsinh(np.clip(d + 3, 0, None) / 3) / np.arcsinh(80 / 3)
        im = (np.clip(d, 0, 1) * 255).astype(np.uint8)[..., ::-1].copy()
        v = Rc.T @ s_mark
        if v[2] > 0:
            x, y = to_pix(v[None], f, cx, cy)[0]
            cv2.circle(im, (int(x), int(y)), 40, (0, 255, 255), 2)
        cv2.putText(im, f"sky as at {ts} (physically consistent for this camera)", (20, 50), 0, 1.3, (0, 255, 255), 2)
        cv2.imwrite(os.path.join(out, f"land_{land[0]}_sky_at_{ts.replace(':', '')}.jpg"),
                    cv2.resize(im, (1500, int(1500 * H / W)), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 90])
        print("rendered", ts, "from", len(use), "keyframes")


if __name__ == "__main__":
    main()
