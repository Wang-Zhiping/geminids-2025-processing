#!/usr/bin/env python3
"""
Preview: what happens to the (star-aligned) meteors if the sky background is taken from one segment.

  * sky mask of the segment: on a fixed tripod the ground is static and stars move, so pixels that
    stars sweep across over the segment are sky
  * stacking coverage: how many frames of the segment cover each pixel of the reference frame
    once everything is star-aligned (the sky rotates ~15 deg/hour)
  * all meteors (from meteor_composite.py's geometry.npz + cache) projected into the reference frame:
    inside sky / hidden by ground / outside the frame

PREVIEW ONLY: half-size, 16-bit decode. The final pipeline is full-resolution float32.

Usage:
  python sky_background_preview.py --work WORKDIR --dirs D1 D2 .. --first NKO_5401 --last NKO_6036 --ref NKO_5726
"""
import argparse, csv, glob, json, math, os

import cv2
import numpy as np

from meteor_composite import decode, lum, to_vec, to_pix, find_stars


def binned_lum(path):
    import rawpy
    with rawpy.imread(path) as r:
        a = r.raw_image_visible.astype(np.float32) - float(np.mean(r.black_level_per_channel))
    h, w = a.shape; h -= h % 2; w -= w % 2
    return a[:h, :w].reshape(h // 2, 2, w // 2, 2).sum(axis=(1, 3))


def sky_mask_from_motion(paths, shape, n=40):
    sel = paths[:: max(1, len(paths) // n)]
    hit = np.zeros(shape, np.float32)
    for p in sel:
        L = binned_lum(p)
        if L.shape != shape:
            L = cv2.resize(L, shape[::-1], interpolation=cv2.INTER_AREA)
        st = find_stars(L, n=1500)
        m = np.zeros(shape, np.float32)
        for x, y, _ in st:
            cv2.circle(m, (int(round(x)), int(round(y))), 2, 1.0, -1)
        hit += m
    hit[hit > 0.4 * len(sel)] = 0                    # static points = hot pixels / ground lights
    dens = cv2.GaussianBlur(hit, (0, 0), 20)
    thr = 0.35 * np.percentile(dens, 90)
    # horizon line: in each column the lowest row that still sees moving stars; all above it is sky
    # (fits mountain skylines without overhangs; vignetted frame edges no longer count as ground)
    above = dens > thr
    H, W = shape
    rows = np.arange(H)[:, None]
    ridge = np.where(above.any(0), (above * rows).max(0), 0).astype(np.float32)
    from scipy.ndimage import median_filter
    ridge = median_filter(ridge, size=31, mode="nearest")
    sky = rows <= ridge[None, :]
    return sky.astype(bool), dens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True, help="output folder of meteor_composite.py")
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--first", required=True); ap.add_argument("--last", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(a.work, f"background_{a.first}_{a.last}")
    os.makedirs(out, exist_ok=True)

    files = sorted({f for d in a.dirs for f in glob.glob(os.path.join(d, "*.NEF"))}, key=os.path.basename)
    name = lambda p: os.path.splitext(os.path.basename(p))[0]
    seg = [p for p in files if a.first <= name(p) <= a.last]
    ex = json.load(open(os.path.join(a.work, "exif.json")))
    from statistics import mode
    e0 = mode(ex[name(p)][2] for p in seg)
    seg = [p for p in seg if ex[name(p)][2] == e0]
    g = np.load(os.path.join(a.work, "geometry.npz"))
    R = dict(zip([str(x) for x in g["names"]], g["R"]))
    f, cx, cy, W, H = float(g["f"]), float(g["cx"]), float(g["cy"]), int(g["W"]), int(g["H"])
    meteors = [str(x) for x in g["meteors"]]
    shape = (H, W)

    print(f"segment {a.first}..{a.last}: {len(seg)} frames, ref {a.ref}")
    sky, _ = sky_mask_from_motion(seg, shape)
    cv2.imwrite(os.path.join(out, "sky_mask.png"), sky.astype(np.uint8) * 255)

    # rotations of segment frames: interpolate between aligned keyframes of the segment (same tripod,
    # sidereal rotation is uniform in time -> slerp in time)
    from scipy.spatial.transform import Rotation as Rot, Slerp
    from datetime import datetime
    tt = lambda n: datetime.fromisoformat(ex[n][0]).timestamp()
    keys = sorted([n for n in R if a.first <= n <= a.last], key=tt)
    sl = Slerp([tt(n) for n in keys], Rot.from_matrix(np.stack([R[n] for n in keys])))
    Rref = R[a.ref]

    # coverage: for each reference pixel, in how many frames is it inside that frame's sky mask
    step = 4
    gy, gx = np.mgrid[0:H:step, 0:W:step]
    vref = to_vec(np.column_stack([gx.ravel(), gy.ravel()]).astype(float), f, cx, cy)
    s_dirs = (Rref @ vref.T).T
    cov = np.zeros(len(vref), np.float32)
    seg_names = [name(p) for p in seg]
    ts = np.clip([tt(n) for n in seg_names], tt(keys[0]), tt(keys[-1]))
    for t in ts[::5]:
        Ri = sl([t]).as_matrix()[0]
        v = (Ri.T @ s_dirs.T).T
        uv = to_pix(v, f, cx, cy)
        ok = (v[:, 2] > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < W - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < H - 1)
        ui, vi = uv[ok, 0].astype(int), uv[ok, 1].astype(int)
        inside = np.zeros(len(v), bool); inside[np.nonzero(ok)[0]] = sky[vi, ui]
        cov += inside
    cov = (cov / len(ts[::5])).reshape(gx.shape)
    cov = cv2.resize(cov, (W, H), interpolation=cv2.INTER_LINEAR)
    np.save(os.path.join(out, "coverage_fraction.npy"), cov.astype(np.float32))

    # reference image (preview)
    ref_path = [p for p in files if name(p) == a.ref][0]
    rgb = decode(ref_path)
    disp = np.zeros_like(rgb)
    for c in range(3):                          # neutralise sky colour for the preview
        ch = rgb[..., c]; med = np.median(ch[sky]); mad = np.median(np.abs(ch[sky] - med)) + 1e-6
        disp[..., c] = (ch - med) / mad
    disp = np.arcsinh(np.clip(disp + 3, 0, None) / 3) / np.arcsinh(60 / 3)

    # meteors into the reference frame
    met = np.zeros_like(rgb)
    rows = []
    gy2, gx2 = np.mgrid[0:H, 0:W]
    vfull = None
    for n in meteors:
        L = np.load(os.path.join(a.work, "cache", n + "_layer.npz"))
        crop, off = L["crop"], L["off"].astype(float)
        for k, sk in enumerate(json.loads(str(L["streaks"]))):
            P = np.array([sk["p1"], sk["p2"]])
            v = (Rref.T @ R[n] @ to_vec(P, f, cx, cy).T).T
            uv = to_pix(v, f, cx, cy)
            samples = np.linspace(0, 1, 21)[:, None]
            vs = v[0] * (1 - samples) + v[1] * samples
            us = to_pix(vs, f, cx, cy)
            inf = (vs[:, 2] > 0) & (us[:, 0] >= 0) & (us[:, 0] < W) & (us[:, 1] >= 0) & (us[:, 1] < H)
            ins = np.array([inf[i] and sky[int(us[i, 1]), int(us[i, 0])] for i in range(len(us))])
            frac = ins.mean()
            state = "visible" if frac > 0.95 else "partly" if frac > 0.05 else \
                    ("behind ground" if inf.mean() > 0.5 else "outside frame")
            rows.append([n, k, ex[n][0], state, round(float(frac), 2), *np.round(uv.ravel()).astype(int)])
        if not crop.size:
            continue
        # remap crop into reference frame within its bbox
        h, w = crop.shape[:2]
        corners = np.array([[0, 0], [w, 0], [0, h], [w, h]], float) + off
        vc = (Rref.T @ R[n] @ to_vec(corners, f, cx, cy).T).T
        if (vc[:, 2] <= 0).any():
            continue
        pc = to_pix(vc, f, cx, cy)
        x0, y0 = np.maximum(np.floor(pc.min(0)).astype(int) - 2, 0)
        x1, y1 = np.minimum(np.ceil(pc.max(0)).astype(int) + 2, [W, H])
        if x1 <= x0 or y1 <= y0:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        v = (R[n].T @ Rref @ to_vec(np.column_stack([xx.ravel(), yy.ravel()]).astype(float), f, cx, cy).T).T
        uv = to_pix(v, f, cx, cy) - off
        mx = uv[:, 0].reshape(xx.shape).astype(np.float32); my = uv[:, 1].reshape(xx.shape).astype(np.float32)
        o = cv2.remap(crop, mx, my, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        np.maximum(met[y0:y1, x0:x1], np.clip(o, 0, None), out=met[y0:y1, x0:x1])
    met *= sky[..., None]                         # meteors behind the mountain are hidden
    Lm = met.mean(2); hv = np.percentile(Lm[Lm > 0.05 * Lm.max()], 80) if (Lm > 0).any() else 1
    md = np.arcsinh(met / hv * 25) / np.arcsinh(25)
    comp = 1 - (1 - np.clip(disp, 0, 1)) * (1 - np.clip(md, 0, 1))     # screen blend
    img = (np.clip(comp, 0, 1) * 255).astype(np.uint8)[..., ::-1].copy()
    cv2.imwrite(os.path.join(out, "preview_sky_plus_meteors.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])

    ann = img.copy()
    for lvl, col in ((0.9, (0, 220, 0)), (0.5, (0, 200, 255)), (0.2, (0, 0, 255))):
        cs, _ = cv2.findContours((cov >= lvl).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(ann, cs, -1, col, 3)
    cs, _ = cv2.findContours(sky.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(ann, cs, -1, (255, 255, 255), 2)
    colors = {"visible": (0, 255, 0), "partly": (0, 220, 255), "behind ground": (255, 0, 255), "outside frame": (0, 0, 255)}
    for i, r in enumerate(rows, 1):
        x1, y1, x2, y2 = r[5:9]
        if r[3] != "outside frame":
            cv2.line(ann, (x1, y1), (x2, y2), colors[r[3]], 2, cv2.LINE_AA)
            cv2.putText(ann, str(i), (int((x1 + x2) / 2) + 5, int((y1 + y2) / 2) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.9, colors[r[3]], 2)
    cv2.imwrite(os.path.join(out, "preview_annotated.jpg"), ann, [cv2.IMWRITE_JPEG_QUALITY, 88])
    with open(os.path.join(out, "meteor_visibility.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["no", "frame", "piece", "time", "state", "fraction_in_sky", "ref_x1", "ref_y1", "ref_x2", "ref_y2"])
        for i, r in enumerate(rows, 1): w.writerow([i] + r)
    from collections import Counter
    c = Counter(r[3] for r in rows)
    print(json.dumps(dict(counts=c, coverage_area_ge90=float((cov >= .9).mean()), coverage_area_ge50=float((cov >= .5).mean()),
                          sky_area=float(sky.mean()), out=out), indent=1))


if __name__ == "__main__":
    main()
