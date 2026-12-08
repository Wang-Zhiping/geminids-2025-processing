#!/usr/bin/env python3
"""
Star-aligned meteor composite for a fixed-tripod sequence (camera may be re-pointed).

For every meteor frame:
  * meteor-only layer  = frame - dilate(max(neighbour frames))   -> stars, sky glow, ground removed
  * keep only the streak(s) found in that difference
Alignment:
  * every frame gets a camera->sky rotation R (fixed tripod + rotating sky == pure rotation)
  * R is chained through keyframes (star matching + Kabsch on unit vectors), including
    across re-pointing breaks when the two sides share sky
Output:
  * all meteor layers projected onto one stereographic sky map, combined with "lighten" (max)
  * meteors_only.tif/jpg, meteors_with_stars.jpg, meteors_numbered.jpg, meteors.csv
  * a least-squares radiant from the great circles of all meteors

Usage:
  python meteor_composite.py --dirs D1 D2 ... --meteors list.txt --out OUT [--workers 4]
"""
import argparse, csv, glob, json, math, os, sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

import cv2
import numpy as np



# ---------------------------------------------------------------- io
def decode(path):
    import rawpy
    with rawpy.imread(path) as r:
        rgb = r.postprocess(half_size=True, gamma=(1, 1), no_auto_bright=True,
                            output_bps=16, use_camera_wb=True, user_flip=0)
    return rgb.astype(np.float32)


def lum(rgb):
    return rgb.mean(axis=2)


def exif_info(path):
    import exifread
    with open(path, "rb") as fh:
        e = exifread.process_file(fh, details=False, stop_tag="EXIF FocalLength")
    et = e.get("EXIF ExposureTime"); et = float(et.values[0].num) / et.values[0].den if et else None
    t = datetime.strptime(str(e["EXIF DateTimeOriginal"]), "%Y:%m:%d %H:%M:%S")
    fl = e.get("EXIF FocalLength")
    fl = float(fl.values[0].num) / fl.values[0].den if fl else None
    return t, fl, et


# ---------------------------------------------------------------- stars
def robust_sigma(x):
    med = np.median(x)
    return med, 1.4826 * np.median(np.abs(x - med)) + 1e-6


def find_stars(L, n=500, border=12):
    hp = L - cv2.GaussianBlur(L, (0, 0), 6)
    sm = cv2.GaussianBlur(hp, (0, 0), 1.0)
    med, s = robust_sigma(sm[::4, ::4])
    peak = (sm == cv2.dilate(sm, np.ones((7, 7), np.uint8))) & (sm > med + 6 * s)
    peak[:border] = peak[-border:] = False
    peak[:, :border] = peak[:, -border:] = False
    ys, xs = np.nonzero(peak)
    fl = sm[ys, xs]
    o = np.argsort(-fl)[: n * 2]
    pts = []
    for y, x, f in zip(ys[o], xs[o], fl[o]):
        w = np.clip(sm[y - 2:y + 3, x - 2:x + 3], 0, None)
        if w.shape != (5, 5) or w.sum() <= 0:
            continue
        gy, gx = np.mgrid[-2:3, -2:3]
        pts.append((x + (gx * w).sum() / w.sum(), y + (gy * w).sum() / w.sum(), f))
        if len(pts) >= n:
            break
    return np.array(pts, np.float64).reshape(-1, 3)


# ---------------------------------------------------------------- meteor layer
def streaks(D, k=6.0, min_len=40, min_ratio=6.0):
    sm = cv2.GaussianBlur(D, (0, 0), 1.2)
    med, s = robust_sigma(sm[::3, ::3])
    seed = sm > med + k * s
    grow = sm > med + 0.5 * k * s
    n, lab = cv2.connectedComponents(grow.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool); keep[np.unique(lab[seed])] = True; keep[0] = False
    bw = cv2.morphologyEx(keep[lab].astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    out = []
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < 25:
            continue
        ys, xs = np.nonzero(lab == i)
        P = np.column_stack([xs, ys]).astype(np.float64)
        m = P.mean(0); ev, evec = np.linalg.eigh(np.cov((P - m).T))
        Lh, Wd = 4 * math.sqrt(max(ev[1], 1e-6)), 4 * math.sqrt(max(ev[0], 1e-6))
        if Lh < min_len or Lh / max(Wd, 1.0) < min_ratio:
            continue
        d = evec[:, 1]; pr = (P - m) @ d
        out.append(dict(p1=(m + d * pr.min()).tolist(), p2=(m + d * pr.max()).tolist(),
                        length=float(pr.max() - pr.min()), flux=float((sm[ys, xs] - med).sum() / s),
                        label=i))
    return out, lab, med, s


def meteor_job(job):
    name, path, nb_paths, cache = job
    outp = os.path.join(cache, name + "_layer.npz")
    if os.path.exists(outp):
        return outp
    cur = decode(path)
    Lc = lum(cur)
    refs = []
    for q in nb_paths:
        nb = decode(q)
        (dx, dy), _ = cv2.phaseCorrelate(lum(nb), Lc)
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        refs.append(cv2.warpAffine(nb, M, (nb.shape[1], nb.shape[0]), flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_REPLICATE))
    ref = np.max(np.stack(refs), axis=0)
    ref = cv2.dilate(ref, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    D = cur - ref
    D[:10] = D[-10:] = 0; D[:, :10] = D[:, -10:] = 0
    found, lab, med, s = streaks(lum(D))
    if not found:                      # known meteor frame: retry with looser limits
        found, lab, med, s = streaks(lum(D), k=4.0, min_len=22, min_ratio=4.0)
    found.sort(key=lambda c: -c["flux"])
    if found:
        top = found[0]["flux"]
        found = [c for c in found if c["flux"] >= 0.3 * top][:3]
    mask = np.zeros(Lc.shape, np.uint8)
    for c in found:
        mask[lab == c["label"]] = 255
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
    soft = cv2.GaussianBlur(mask.astype(np.float32) / 255, (0, 0), 3)
    layer = np.clip(D - np.median(D[::4, ::4], axis=(0, 1)), 0, None) * soft[..., None]
    ys, xs = np.nonzero(soft > 0.01)
    if len(xs):
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    else:
        x0 = x1 = y0 = y1 = 0
    np.savez_compressed(outp, crop=layer[y0:y1, x0:x1].astype(np.float32), off=np.array([x0, y0]),
                        stars=find_stars(Lc), shape=np.array(Lc.shape),
                        streaks=json.dumps([{k: v for k, v in c.items() if k != "label"} for c in found]))
    return outp


def star_job(job):
    name, path, cache = job
    outp = os.path.join(cache, name + "_stars.npy")
    if not os.path.exists(outp):
        np.save(outp, find_stars(lum(decode(path))))
    return outp


# ---------------------------------------------------------------- geometry
LENS = {"k1": 0.0, "k2": 0.0}          # radial distortion in units of the focal length (set_lens)


def set_lens(k1=0.0, k2=0.0):
    LENS["k1"], LENS["k2"] = float(k1), float(k2)


def _dfac(r2):
    return 1 + LENS["k1"] * r2 + LENS["k2"] * r2 * r2


def to_vec(xy, f, cx, cy):
    """pixel -> unit vector in camera frame (undistorting radially)."""
    xd = (np.asarray(xy, float)[:, 0] - cx) / f; yd = (np.asarray(xy, float)[:, 1] - cy) / f
    xu, yu = xd.copy(), yd.copy()
    if LENS["k1"] or LENS["k2"]:
        for _ in range(8):
            d = _dfac(xu * xu + yu * yu); xu = xd / d; yu = yd / d
    v = np.column_stack([xu, yu, np.ones(len(xu))])
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def to_pix(v, f, cx, cy):
    """unit vector in camera frame -> pixel (applying radial distortion)."""
    x = v[:, 0] / v[:, 2]; y = v[:, 1] / v[:, 2]
    d = _dfac(x * x + y * y)
    return np.column_stack([x * d * f + cx, y * d * f + cy])


def kabsch(a, b):
    """R such that R @ b ~ a (rows are unit vectors)."""
    U, _, Vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(U @ Vt))
    return U @ np.diag([1, 1, d]) @ Vt


def _triangles(V, k=6):
    """triangles (star + 2 of its k nearest neighbours); feature = sorted angular side lengths."""
    from itertools import combinations
    from scipy.spatial import cKDTree
    _, nn = cKDTree(V).query(V, k + 1)
    tri, feat = [], []
    for i in range(len(V)):
        for j, l in combinations(nn[i, 1:], 2):
            idx = (i, j, l)
            P = V[list(idx)]
            sides = [np.arccos(np.clip(P[(m + 1) % 3] @ P[(m + 2) % 3], -1, 1)) for m in range(3)]
            o = np.argsort(sides)              # vertex m is opposite side m -> canonical order
            tri.append([idx[m] for m in o]); feat.append(np.sort(sides))
    return np.array(tri), np.array(feat)


def match_rotation(sa, sb, f, cx, cy, n_stars=160, tol_px=2.5, max_trials=4000, seed=0):
    """rotation R mapping frame-b camera vectors to frame-a camera vectors (R @ vb ~ va).
    Triangles are matched by *angular* side lengths, which a camera rotation leaves unchanged,
    so this works for large sky rotation / re-pointing as long as some sky overlaps."""
    from scipy.spatial import cKDTree
    A, B = sa[:n_stars, :2], sb[:n_stars, :2]
    if len(A) < 10 or len(B) < 10:
        return None, "too few stars"
    VA, VB = to_vec(A, f, cx, cy), to_vec(B, f, cx, cy)
    ta, fa = _triangles(VA); tb, fb = _triangles(VB)
    tolf = 1.5 / f
    pairs = cKDTree(fa).query_ball_point(fb, tolf)
    cand = [(ia, ib) for ib, lst in enumerate(pairs) for ia in lst]
    if not cand:
        return None, "no triangle matches"
    rng = np.random.default_rng(seed)
    if len(cand) > max_trials:
        cand = [cand[i] for i in rng.choice(len(cand), max_trials, replace=False)]
    treeA = cKDTree(VA); tol = tol_px / f
    best, bestn = None, 0
    for ia, ib in cand:
        R = kabsch(VA[ta[ia]], VB[tb[ib]])
        d, _ = treeA.query((R @ VB.T).T)
        n = int((d < tol).sum())
        if n > bestn:
            best, bestn = R, n
    if bestn < 8:
        return None, f"best consensus only {bestn} stars"
    R = best
    for t in (2 * tol, tol, tol):
        d, j = treeA.query((R @ VB.T).T)
        ok = d < t
        R = kabsch(VA[j[ok]], VB[ok])
    pred = to_pix((R @ VB[ok].T).T, f, cx, cy)
    res = np.linalg.norm(pred - A[j[ok]], axis=1)
    return R, dict(n=int(ok.sum()), rms=float(np.sqrt((res ** 2).mean())))


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True, help="folders holding the continuous sequence")
    ap.add_argument("--meteors", required=True, help="text/CSV file; any token like NKO_1234 is a meteor frame")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--key-step", type=int, default=25, help="keyframe spacing inside a segment")
    ap.add_argument("--gap", type=float, default=60, help="seconds without frames = possible re-pointing")
    ap.add_argument("--focal-mm", type=float, default=None)
    ap.add_argument("--lens", default=None, help="lens.json from calibrate_lens.py (focal_px, k1, k2)")
    ap.add_argument("--scale", type=float, default=1.0, help="output scale vs. native half-size pixels")
    ap.add_argument("--pixel-um", type=float, default=5.967, help="sensor pixel pitch (D600 5.967, A7C II 5.12)")
    ap.add_argument("--focal-range", type=float, nargs=2, default=None,
                    help="only use frames whose EXIF focal length (mm) is in this range (zoom lenses)")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True); cache = os.path.join(a.out, "cache"); os.makedirs(cache, exist_ok=True)
    # folder order first: camera file numbers restart in a new folder (WZP09999 -> WZP00001)
    files = sorted({f for d in a.dirs for f in glob.glob(os.path.join(d, "*")) if f.lower().endswith((".nef", ".arw"))},
                   key=lambda f: (os.path.basename(os.path.dirname(f)), os.path.basename(f)))
    names = [os.path.splitext(os.path.basename(f))[0] for f in files]
    pos = {n: i for i, n in enumerate(names)}
    import re
    wanted = sorted(set(re.findall(r"[A-Z]{3}_?\d{4,5}", open(a.meteors, encoding="utf-8-sig").read())) & set(names),
                    key=lambda n: pos[n])
    print(f"{len(files)} frames, {len(wanted)} meteor frames")

    # EXIF -> segments
    ex_p = os.path.join(a.out, "exif.json")
    if os.path.exists(ex_p):
        ex = json.load(open(ex_p))
    else:
        ex = {}
        for f, n in zip(files, names):
            t, fl, et = exif_info(f); ex[n] = [t.isoformat(), fl, et]
        json.dump(ex, open(ex_p, "w"))
    if a.focal_range:
        keep = [i for i, n in enumerate(names) if ex[n][1] and a.focal_range[0] <= ex[n][1] <= a.focal_range[1]]
        files = [files[i] for i in keep]; names = [names[i] for i in keep]
        pos = {n: i for i, n in enumerate(names)}
        wanted = [n for n in wanted if n in pos]
        print(f"   focal {a.focal_range}: {len(files)} frames, {len(wanted)} meteor frames")
    times = [datetime.fromisoformat(ex[n][0]) for n in names]
    seg = [0]
    for i in range(1, len(names)):
        seg.append(seg[-1] + ((times[i] - times[i - 1]).total_seconds() > a.gap))
    focal = a.focal_mm or ex[names[0]][1] or 35.0

    # jobs
    def nbrs(i):
        out = [j for j in (i - 1, i + 1) if 0 <= j < len(names) and seg[j] == seg[i] and names[j] not in wanted]
        if len(out) < 2:
            out += [j for j in (i - 2, i + 2) if 0 <= j < len(names) and seg[j] == seg[i] and names[j] not in wanted]
        return [files[j] for j in out[:2]]
    mjobs = [(n, files[pos[n]], nbrs(pos[n]), cache) for n in wanted]
    keys = set()
    for s in sorted(set(seg)):
        idx = [i for i in range(len(names)) if seg[i] == s]
        keys |= set(idx[::a.key_step]) | {idx[0], idx[-1]}
    from statistics import mode
    exp0 = mode(ex[n][2] for n in names)
    keys = sorted(k for k in keys if names[k] not in wanted and ex[names[k]][2] == exp0)
    sjobs = [(names[k], files[k], cache) for k in keys]
    print(f"[1/3] decoding: {len(mjobs)} meteor frames (+neighbours), {len(sjobs)} keyframes")
    with ProcessPoolExecutor(a.workers) as ex_:
        for i, _ in enumerate(ex_.map(meteor_job, mjobs)):
            if (i + 1) % 10 == 0: print(f"   meteor {i + 1}/{len(mjobs)}", flush=True)
        for i, _ in enumerate(ex_.map(star_job, sjobs)):
            if (i + 1) % 25 == 0: print(f"   key {i + 1}/{len(sjobs)}", flush=True)

    layers = {n: np.load(os.path.join(cache, n + "_layer.npz")) for n in wanted}
    H, W = layers[wanted[0]]["shape"]
    cx, cy = (W - 1) / 2, (H - 1) / 2
    f = focal * 1000 / (2 * a.pixel_um)       # half-size decode
    if a.lens:
        L_ = json.load(open(a.lens)); f = L_["focal_px"]; set_lens(L_["k1"], L_["k2"])
        print(f"   lens model: f={f:.1f}px k1={L_['k1']:.4f} k2={L_['k2']:.4f}")
    stars = {n: layers[n]["stars"] for n in wanted}
    stars.update({names[k]: np.load(os.path.join(cache, names[k] + "_stars.npy")) for k in keys})

    # [2/3] chain rotations along time
    print("[2/3] star alignment (chained)")
    chain = sorted(stars, key=lambda n: pos[n])
    Rabs = {chain[0]: np.eye(3)}
    log, parts, comp = [], [], 0
    part_of = {chain[0]: 0}
    for prev, cur in zip(chain, chain[1:]):
        R, info = match_rotation(stars[prev], stars[cur], f, cx, cy)
        if R is None:                      # try to bridge from an earlier frame of the same part
            for back in reversed(list(Rabs)[-9:-1]):
                R, info2 = match_rotation(stars[back], stars[cur], f, cx, cy)
                if R is not None:
                    prev, info = back, info2; break
        if R is None:
            comp += 1; Rabs[cur] = np.eye(3); part_of[cur] = comp
            log.append(dict(a=prev, b=cur, ok=False, why=str(info)))
            continue
        Rabs[cur] = Rabs[prev] @ R; part_of[cur] = part_of[prev]
        log.append(dict(a=prev, b=cur, ok=True, **info, seg_break=seg[pos[prev]] != seg[pos[cur]]))
    with open(os.path.join(a.out, "alignment_log.jsonl"), "w") as fh:
        for r in log: fh.write(json.dumps(r) + "\n")
    bad = [r for r in log if not r["ok"]]
    rms = [r["rms"] for r in log if r["ok"]]
    print(f"   pairs {len(log)}, failed {len(bad)}, median rms {np.median(rms):.2f}px, max {np.max(rms):.2f}px")
    for r in bad: print("   ! no overlap", r["a"], "->", r["b"], r["why"])

    # use the part with most meteors
    from collections import Counter
    cnt = Counter(part_of[n] for n in wanted)
    main_part = cnt.most_common(1)[0][0]
    use = [n for n in wanted if part_of[n] == main_part]
    gn = [n for n in Rabs if part_of[n] == main_part]
    np.savez(os.path.join(a.out, "geometry.npz"), names=np.array(gn), R=np.stack([Rabs[n] for n in gn]),
             f=f, cx=cx, cy=cy, W=W, H=H, meteors=np.array(use), k1=LENS["k1"], k2=LENS["k2"])
    skipped = [n for n in wanted if part_of[n] != main_part]

    # [3/3] project to a common stereographic sky map
    print(f"[3/3] compositing {len(use)} meteor frames" + (f", {len(skipped)} in unconnected parts" if skipped else ""))
    mets = []
    for n in use:
        for k, sk in enumerate(json.loads(str(layers[n]["streaks"]))):
            v = to_vec(np.array([sk["p1"], sk["p2"]]), f, cx, cy)
            mets.append(dict(frame=n, k=k, v=(Rabs[n] @ v.T).T, flux=sk["flux"], length=sk["length"]))
    if not mets:
        sys.exit("no streaks found")
    # pieces of one meteor in one frame (broken by a star / dilation) -> one meteor
    merged = []
    for m in mets:
        nm = np.cross(*m["v"]); nm /= np.linalg.norm(nm)
        for o in merged:
            if o["frame"] != m["frame"]:
                continue
            no = np.cross(*o["v"]); no /= np.linalg.norm(no)
            if abs(nm @ no) > math.cos(math.radians(1.0)):
                P = np.vstack([o["v"], m["v"]]); ref = o["v"][0]
                ang = [math.acos(np.clip(ref @ q, -1, 1)) for q in P]
                o["v"] = P[[int(np.argmin(ang)), int(np.argmax(ang))]]
                o["flux"] += m["flux"]; o["length"] += m["length"]
                break
        else:
            merged.append(m)
    mets = merged
    c = np.mean([m["v"].mean(0) for m in mets], axis=0); c /= np.linalg.norm(c)
    up = Rabs[use[0]] @ np.array([0, -1, 0.0])
    e1 = np.cross(up, c); e1 /= np.linalg.norm(e1); e2 = np.cross(c, e1)
    Bm = np.stack([e1, -e2, c])                # rows: canvas x, canvas y(down), centre

    def stereo(v):
        w = v @ Bm.T
        k = 2 / (1 + w[:, 2])
        return np.column_stack([w[:, 0] * k, w[:, 1] * k])

    def inv_stereo(p):
        r2 = (p ** 2).sum(1)
        w = np.column_stack([4 * p[:, 0], 4 * p[:, 1], 4 - r2]) / (4 + r2)[:, None]
        return w @ Bm

    S = f * a.scale / 2                        # stereographic: centre scale = f*scale
    normals0 = np.array([np.cross(*m["v"]) / np.linalg.norm(np.cross(*m["v"])) for m in mets])
    _, ev0 = np.linalg.eigh(normals0.T @ normals0); r0 = ev0[:, 0] * (1 if ev0[:, 0] @ c > 0 else -1)
    endpoints = np.vstack([stereo(m["v"]) for m in mets] + [stereo(r0[None])]) * S
    pad = 250 * a.scale
    lo, hi = endpoints.min(0) - pad, endpoints.max(0) + pad
    CW, CH = int(hi[0] - lo[0]), int(hi[1] - lo[1])
    print(f"   canvas {CW} x {CH}")
    canvas = np.zeros((CH, CW, 3), np.float32)
    starbg = np.zeros((CH, CW), np.float32)

    def render(img, off, R, target, mode="max"):
        h, w = img.shape[:2]
        corners = np.array([[0, 0], [w, 0], [0, h], [w, h], [w / 2, 0], [w / 2, h], [0, h / 2], [w, h / 2]], float) + off
        pc = stereo((R @ to_vec(corners, f, cx, cy).T).T) * S - lo
        x0, y0 = np.floor(pc.min(0)).astype(int) - 2
        x1, y1 = np.ceil(pc.max(0)).astype(int) + 2
        x0, y0 = max(x0, 0), max(y0, 0); x1, y1 = min(x1, CW), min(y1, CH)
        if x1 <= x0 or y1 <= y0:
            return
        gx, gy = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
        p = (np.column_stack([gx.ravel(), gy.ravel()]) + lo) / S
        v = (R.T @ inv_stereo(p).T).T
        front = v[:, 2] > 0.05
        uv = to_pix(np.where(front[:, None], v, 1), f, cx, cy) - off
        mx = np.where(front, uv[:, 0], -1).reshape(gx.shape).astype(np.float32)
        my = np.where(front, uv[:, 1], -1).reshape(gx.shape).astype(np.float32)
        out = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        tgt = target[y0:y1, x0:x1]
        np.maximum(tgt, out, out=tgt)

    for n in use:
        L = layers[n]
        if L["crop"].size:
            render(L["crop"], L["off"].astype(float), Rabs[n], canvas)
    # faint star background from keyframes of the main part (context only)
    bg_frames = [n for n in chain if part_of[n] == main_part and n not in wanted][::4]
    for n in bg_frames:
        sl = stars[n]
        img = np.zeros((H, W), np.float32)
        for x, y, fl in sl[:300]:
            cv2.circle(img, (int(round(x)), int(round(y))), 1, float(fl), -1, lineType=cv2.LINE_AA)
        render(img, np.zeros(2), Rabs[n], starbg)

    # radiant: least squares pole of all great circles
    normals = np.array([np.cross(m["v"][0], m["v"][1]) / np.linalg.norm(np.cross(m["v"][0], m["v"][1])) for m in mets])
    w_ = np.array([math.sqrt(max(m["length"], 1)) for m in mets])
    ev, evec = np.linalg.eigh((normals * w_[:, None]).T @ normals)
    rad = evec[:, 0]
    if rad @ c < 0: rad = -rad
    for m, nrm in zip(mets, normals):
        m["off_radiant_deg"] = math.degrees(math.asin(min(1, abs(nrm @ rad))))
        mid = m["v"].mean(0); mid /= np.linalg.norm(mid)
        m["dist_radiant_deg"] = math.degrees(math.acos(np.clip(mid @ rad, -1, 1)))
        # meteors move away from the radiant: the end nearer the radiant is the start
        d0 = math.acos(np.clip(m["v"][0] @ rad, -1, 1)); d1 = math.acos(np.clip(m["v"][1] @ rad, -1, 1))
        m["points_away"] = True  # undirected streak; kept for reference
    rad_px = stereo(rad[None])[0] * S - lo

    # outputs
    Lc_ = canvas.mean(2); val = Lc_[Lc_ > 0.05 * Lc_.max()]
    hi_v = np.percentile(val, 80) if val.size else 1
    disp = np.arcsinh(np.clip(canvas / hi_v, 0, None) * 25) / np.arcsinh(25)
    disp8 = (np.clip(disp, 0, 1) * 255).astype(np.uint8)[..., ::-1]
    cv2.imwrite(os.path.join(a.out, "meteors_only.jpg"), disp8, [cv2.IMWRITE_JPEG_QUALITY, 92])
    import tifffile
    tifffile.imwrite(os.path.join(a.out, "meteors_only_linear16.tif"),
                     (np.clip(canvas / (canvas.max() + 1e-6), 0, 1) * 65535).astype(np.uint16))
    sb = starbg / (np.percentile(starbg[starbg > 0], 99) + 1e-6) if (starbg > 0).any() else starbg
    sb8 = (np.clip(sb, 0, 1) * 90).astype(np.uint8)
    with_stars = np.maximum(disp8, cv2.merge([sb8] * 3))
    cv2.imwrite(os.path.join(a.out, "meteors_with_stars.jpg"), with_stars, [cv2.IMWRITE_JPEG_QUALITY, 92])
    num = with_stars.copy()
    for i, m in enumerate(mets, 1):
        p = stereo(m["v"]) * S - lo
        q = p.mean(0).astype(int)
        col = (80, 220, 255) if m["off_radiant_deg"] < 3 else (80, 80, 255)
        cv2.putText(num, str(i), (int(q[0]) + 6, int(q[1]) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
        # back-extension towards the radiant (dotted)
        a0 = p[np.argmin([math.acos(np.clip(v @ rad, -1, 1)) for v in m["v"]])]
        cv2.line(num, tuple(int(t) for t in a0), tuple(int(t) for t in rad_px), (60, 60, 60), 1, cv2.LINE_AA)
    cv2.drawMarker(num, tuple(int(t) for t in rad_px), (0, 255, 0), cv2.MARKER_CROSS, 40, 2)
    cv2.imwrite(os.path.join(a.out, "meteors_numbered.jpg"), num, [cv2.IMWRITE_JPEG_QUALITY, 90])
    with open(os.path.join(a.out, "meteors.csv"), "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["no", "frame", "time", "segment", "length_px", "snr_flux", "dist_to_radiant_deg", "off_radiant_deg",
                     "canvas_x1", "canvas_y1", "canvas_x2", "canvas_y2"])
        for i, m in enumerate(mets, 1):
            p = stereo(m["v"]) * S - lo
            wr.writerow([i, m["frame"], ex[m["frame"]][0], seg[pos[m["frame"]]], round(m["length"]), round(m["flux"]),
                         round(m["dist_radiant_deg"], 1), round(m["off_radiant_deg"], 2), *np.round(p.ravel()).astype(int)])
    no_streak = [n for n in use if not json.loads(str(layers[n]["streaks"]))]
    summary = dict(meteor_frames=len(wanted), composited_frames=len(use) - len(no_streak), streaks=len(mets),
                   no_streak_found=no_streak, unconnected_frames=skipped, failed_pairs=len(bad),
                   median_rms_px=float(np.median(rms)), focal_px=f,
                   on_radiant_within_3deg=sum(m["off_radiant_deg"] < 3 for m in mets),
                   off_radiant=[(i + 1, m["frame"], round(m["off_radiant_deg"], 1)) for i, m in enumerate(mets) if m["off_radiant_deg"] >= 3])
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
