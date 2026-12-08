#!/usr/bin/env python3
"""
Meteor candidate detector for fixed-tripod (or tracked) RAW sequences.

Stage 1 (parallel): RAW -> 2x2 binned luminance -> downscale -> high-pass, cached as .npy
Stage 2 (sequential): for each frame, shift neighbours onto it (phase correlation on sky),
         take their max, dilate it, subtract -> only "new" light remains -> find long thin streaks.
Stage 3: flag streaks that continue in neighbour frames (satellites / planes),
         write CSV + contact sheets, and score against a ground-truth folder if given.

Usage:
  python3 detect_meteors.py --in DIR [DIR ...] --out OUTDIR [--truth DIR] [--workers 4]
"""
import argparse, csv, glob, math, os, sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

DOWN = 2          # extra downscale after 2x2 bayer binning -> total factor 4
RAW_EXT = (".nef", ".arw", ".cr2", ".cr3", ".dng", ".raf", ".orf", ".rw2")


# ---------------------------------------------------------------- stage 1
def load_small(path):
    import rawpy
    with rawpy.imread(path) as r:
        a = r.raw_image_visible.astype(np.float32)
        bl = float(np.mean(r.black_level_per_channel))
    a -= bl
    h, w = a.shape
    h -= h % 2; w -= w % 2
    a = a[:h, :w].reshape(h // 2, 2, w // 2, 2).sum(axis=(1, 3))   # 2x2 bayer bin = luminance
    a = cv2.resize(a, (a.shape[1] // DOWN, a.shape[0] // DOWN), interpolation=cv2.INTER_AREA)
    return a


def stage1_one(args):
    path, cache = args
    out = os.path.join(cache, os.path.splitext(os.path.basename(path))[0] + ".npy")
    if os.path.exists(out):
        return out
    try:
        a = load_small(path)
    except Exception as e:
        print(f"  ! failed {path}: {e}", file=sys.stderr)
        return None
    np.save(out, a.astype(np.float32))
    return out


def highpass(a):
    bg = cv2.GaussianBlur(a, (0, 0), 20)
    return a - bg


# ---------------------------------------------------------------- helpers
def robust_sigma(x):
    x = x[np.isfinite(x)]
    med = np.median(x)
    return 1.4826 * np.median(np.abs(x - med)) + 1e-6


def make_sky_mask(median_img, override=None):
    h, w = median_img.shape
    if override:
        m = cv2.imread(override, cv2.IMREAD_GRAYSCALE)
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        return m > 127
    # sky = brighter, smoother part; ground = dark. Otsu on heavily blurred log image.
    b = cv2.GaussianBlur(np.log1p(np.clip(median_img, 0, None)), (0, 0), 15)
    b8 = cv2.normalize(b, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, m = cv2.threshold(b8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # keep the largest component touching the top edge
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    best, area = 0, 0
    for i in range(1, n):
        x, y, ww, hh, ar = stats[i]
        if y == 0 and ar > area:
            best, area = i, ar
    sky = (lab == best) if best else np.ones_like(m, bool)
    # buffer band away from the horizon / tree tops, and away from frame border
    sky = cv2.erode(sky.astype(np.uint8), np.ones((25, 25), np.uint8)).astype(bool)
    sky[:8] = sky[-8:] = False
    sky[:, :8] = sky[:, -8:] = False
    return sky


def shift_of(a, b, mask):
    """translation that maps b onto a (phase correlation inside mask)."""
    win = cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F)
    aa = np.where(mask, np.clip(a, 0, None), 0).astype(np.float32)
    bb = np.where(mask, np.clip(b, 0, None), 0).astype(np.float32)
    (dx, dy), resp = cv2.phaseCorrelate(bb, aa, win)
    return dx, dy, resp


def warp(img, dx, dy):
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, M, img.shape[::-1], flags=cv2.INTER_LINEAR, borderValue=0)


def streaks(diff, sigma, sky, k_seed, min_len, min_ratio):
    sm = cv2.GaussianBlur(diff, (0, 0), 1.0)
    s = robust_sigma(sm[sky])
    seed = (sm > k_seed * s) & sky
    grow = (sm > 0.6 * k_seed * s) & sky
    # hysteresis: keep "grow" components that contain a seed
    n, lab = cv2.connectedComponents(grow.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    keep[np.unique(lab[seed])] = True
    keep[0] = False
    bw = keep[lab].astype(np.uint8)
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    out = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < 8:
            continue
        ys, xs = np.nonzero(lab == i)
        pts = np.column_stack([xs, ys]).astype(np.float32)
        mean = pts.mean(0)
        cov = np.cov((pts - mean).T)
        ev, evec = np.linalg.eigh(cov)
        L = 4 * math.sqrt(max(ev[1], 1e-6))          # ~full length of a uniform line
        W = 4 * math.sqrt(max(ev[0], 1e-6))
        if L < min_len or L / max(W, 1.0) < min_ratio:
            continue
        d = evec[:, 1]
        proj = (pts - mean) @ d
        p1 = mean + d * proj.min()
        p2 = mean + d * proj.max()
        flux = float(sm[ys, xs].sum() / s)
        peak = float(sm[ys, xs].max() / s)
        ang = math.degrees(math.atan2(d[1], d[0])) % 180
        out.append(dict(x1=p1[0], y1=p1[1], x2=p2[0], y2=p2[1], length=float(np.hypot(*(p2 - p1))),
                        width=W, angle=ang, snr_flux=flux, snr_peak=peak))
    return out


def merge_collinear(cands, ang_tol=4, dist_tol=6, gap_tol=60):
    """join broken pieces of the same streak in one frame; count pieces (plane lights blink)."""
    cands = sorted(cands, key=lambda c: -c["length"])
    merged = []
    for c in cands:
        c.setdefault("pieces", 1)
        hit = None
        for m in merged:
            da = abs(c["angle"] - m["angle"]); da = min(da, 180 - da)
            if da > ang_tol:
                continue
            if perp_dist(m, (c["x1"] + c["x2"]) / 2, (c["y1"] + c["y2"]) / 2) > dist_tol:
                continue
            if seg_gap(m, c) > gap_tol:
                continue
            hit = m; break
        if hit is None:
            merged.append(dict(c))
        else:
            pts = np.array([[hit["x1"], hit["y1"]], [hit["x2"], hit["y2"]], [c["x1"], c["y1"]], [c["x2"], c["y2"]]])
            d = np.array([math.cos(math.radians(hit["angle"])), math.sin(math.radians(hit["angle"]))])
            pr = pts @ d
            a, b = pts[pr.argmin()], pts[pr.argmax()]
            hit.update(x1=a[0], y1=a[1], x2=b[0], y2=b[1], length=float(np.hypot(*(b - a))))
            hit["snr_flux"] += c["snr_flux"]; hit["snr_peak"] = max(hit["snr_peak"], c["snr_peak"])
            hit["pieces"] += c["pieces"]
    return merged


def perp_dist(seg, x, y):
    dx, dy = seg["x2"] - seg["x1"], seg["y2"] - seg["y1"]
    n = math.hypot(dx, dy) + 1e-6
    return abs(dy * (x - seg["x1"]) - dx * (y - seg["y1"])) / n


def seg_gap(a, b):
    d = np.array([a["x2"] - a["x1"], a["y2"] - a["y1"]]); n = np.linalg.norm(d) + 1e-6; d /= n
    pa = [0, n]
    pb = sorted([np.dot([b["x1"] - a["x1"], b["y1"] - a["y1"]], d), np.dot([b["x2"] - a["x1"], b["y2"] - a["y1"]], d)])
    return max(0, pb[0] - pa[1], pa[0] - pb[1])


def stretch(img, lo=None, hi=None):
    lo = np.percentile(img, 5) if lo is None else lo
    hi = np.percentile(img, 99.8) if hi is None else hi
    x = np.clip((img - lo) / (hi - lo + 1e-6), 0, 1)
    return (np.arcsinh(x * 8) / np.arcsinh(8) * 255).astype(np.uint8)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--truth", help="folder whose RAW file names are known meteors")
    ap.add_argument("--mask", help="optional sky mask PNG (white = sky)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--k", type=float, default=5.0, help="seed threshold in sigma")
    ap.add_argument("--min-len", type=float, default=18, help="min streak length (downscaled px)")
    ap.add_argument("--min-ratio", type=float, default=5.0)
    ap.add_argument("--nb", type=int, default=2, help="neighbours on each side")
    a = ap.parse_args()

    files = []
    for d in a.inp:
        files += [f for f in glob.glob(os.path.join(d, "*")) if f.lower().endswith(RAW_EXT)]
    files = sorted(set(files), key=lambda p: os.path.basename(p))
    if not files:
        sys.exit("no RAW files found")
    cache = os.path.join(a.out, "cache"); os.makedirs(cache, exist_ok=True)
    print(f"[1/3] decoding {len(files)} RAW files with {a.workers} workers (cached, resumable)")
    with ProcessPoolExecutor(a.workers) as ex:
        npys = []
        for i, r in enumerate(ex.map(stage1_one, [(f, cache) for f in files], chunksize=2)):
            npys.append(r)
            if (i + 1) % 50 == 0 or i + 1 == len(files):
                print(f"   {i + 1}/{len(files)}", flush=True)
    pairs = [(f, n) for f, n in zip(files, npys) if n]
    names = [os.path.splitext(os.path.basename(f))[0] for f, _ in pairs]
    load = lambda i: highpass(np.load(pairs[i][1]))

    # sky mask from the median of ~40 frames spread over the sequence
    idx = np.linspace(0, len(pairs) - 1, min(40, len(pairs))).astype(int)
    med = np.median(np.stack([np.load(pairs[i][1]) for i in idx]), axis=0)
    sky = make_sky_mask(med, a.mask)
    gnd = ~cv2.dilate(sky.astype(np.uint8), np.ones((41, 41), np.uint8)).astype(bool)
    cv2.imwrite(os.path.join(a.out, "median.jpg"), stretch(med))
    vis = cv2.cvtColor(stretch(med), cv2.COLOR_GRAY2BGR); vis[~sky] = (vis[~sky] * 0.35).astype(np.uint8)
    cv2.imwrite(os.path.join(a.out, "sky_mask_preview.jpg"), vis)

    print(f"[2/3] difference + streak search on {len(pairs)} frames")
    N = len(pairs); buf = {}
    get = lambda i: buf.setdefault(i, load(i))
    all_c, shifts = [], []
    for i in range(N):
        for k in list(buf):
            if k < i - a.nb:
                del buf[k]
        cur = get(i)
        refs = []
        for j in range(max(0, i - a.nb), min(N, i + a.nb + 1)):
            if j == i:
                continue
            nb = get(j)
            dx, dy, _ = shift_of(cur, nb, sky)
            refs.append(warp(nb, dx, dy))
            if j == i + 1:
                gdx, gdy = (shift_of(cur, nb, gnd)[:2] if gnd.sum() > 5000 else (np.nan, np.nan))
                shifts.append((names[i], dx, dy, gdx, gdy))
        ref = np.max(np.stack(refs), axis=0)
        ref = cv2.dilate(ref, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        diff = cur - ref
        cs = merge_collinear(streaks(diff, None, sky, a.k, a.min_len, a.min_ratio))
        for c in cs:
            c["frame"] = names[i]; c["idx"] = i
        all_c += cs
        if (i + 1) % 100 == 0 or i + 1 == N:
            print(f"   {i + 1}/{N}  candidates so far: {len(all_c)}", flush=True)

    # satellites / planes: same line continues in an adjacent frame
    by = {}
    for c in all_c:
        by.setdefault(c["idx"], []).append(c)
    for c in all_c:
        c["moving_track"] = 0
        for j in (c["idx"] - 1, c["idx"] + 1):
            for o in by.get(j, []):
                da = abs(c["angle"] - o["angle"]); da = min(da, 180 - da)
                if da < 4 and perp_dist(c, (o["x1"] + o["x2"]) / 2, (o["y1"] + o["y2"]) / 2) < 8:
                    c["moving_track"] = 1
        c["kind"] = ("plane?" if c["pieces"] >= 3 else "satellite/plane?" if c["moving_track"] else "meteor?")

    print("[3/3] writing results")
    S = 2 * DOWN
    with open(os.path.join(a.out, "candidates.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "kind", "snr_flux", "snr_peak", "length_px_full", "angle", "pieces",
                    "x1", "y1", "x2", "y2"])
        for c in sorted(all_c, key=lambda c: (c["frame"], -c["snr_flux"])):
            w.writerow([c["frame"], c["kind"], round(c["snr_flux"], 1), round(c["snr_peak"], 1),
                        round(c["length"] * S), round(c["angle"], 1), c["pieces"],
                        *[round(v * S) for v in (c["x1"], c["y1"], c["x2"], c["y2"])]])
    with open(os.path.join(a.out, "shifts.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["frame", "sky_dx", "sky_dy", "ground_dx", "ground_dy"])
        w.writerows([(n, round(x, 2), round(y, 2), round(gx, 2), round(gy, 2)) for n, x, y, gx, gy in shifts])
    sh = np.array([s[1:] for s in shifts], float)
    if len(sh):
        sky_m = np.nanmedian(np.hypot(sh[:, 0], sh[:, 1])); gnd_m = np.nanmedian(np.hypot(sh[:, 2], sh[:, 3]))
        mode = "fixed tripod (sky drifts, ground still)" if sky_m > 2 * max(gnd_m, 0.1) else \
               "tracker (ground drifts)" if gnd_m > 2 * max(sky_m, 0.1) else "unclear"
        print(f"   median shift per frame (downscaled px): sky {sky_m:.2f}, ground {gnd_m:.2f}  -> {mode}")

    contact_sheets(all_c, pairs, names, a.out)

    if a.truth:
        truth = {os.path.splitext(os.path.basename(f))[0] for f in glob.glob(os.path.join(a.truth, "*"))
                 if f.lower().endswith(RAW_EXT)}
        truth &= set(names)
        met = {c["frame"] for c in all_c if c["kind"] == "meteor?"}
        anyc = {c["frame"] for c in all_c}
        print(f"\n   ground truth frames in this run: {len(truth)}")
        print(f"   found as 'meteor?': {len(truth & met)}/{len(truth)}   found as any candidate: {len(truth & anyc)}/{len(truth)}")
        print(f"   missed: {sorted(truth - anyc)}")
        print(f"   frames flagged 'meteor?': {len(met)}  (of which not in truth: {len(met - truth)})")
    print(f"\n   total candidates {len(all_c)}  -> {a.out}/candidates.csv, sheets/*.jpg")


def contact_sheets(all_c, pairs, names, out, per=30, cols=6, tile=220):
    sd = os.path.join(out, "sheets"); os.makedirs(sd, exist_ok=True)
    for f in glob.glob(os.path.join(sd, "*.jpg")):
        os.remove(f)
    order = sorted(all_c, key=lambda c: (c["kind"] != "meteor?", -c["snr_flux"]))
    for s in range(0, len(order), per):
        chunk = order[s:s + per]
        rows = math.ceil(len(chunk) / cols)
        sheet = np.zeros((rows * (tile + 18), cols * tile, 3), np.uint8)
        for k, c in enumerate(chunk):
            img = highpass(np.load(pairs[c["idx"]][1]))
            cx, cy = (c["x1"] + c["x2"]) / 2, (c["y1"] + c["y2"]) / 2
            half = max(40, c["length"] * 0.7)
            x0, y0 = int(max(0, cx - half)), int(max(0, cy - half))
            x1, y1 = int(min(img.shape[1], cx + half)), int(min(img.shape[0], cy + half))
            crop = img[y0:y1, x0:x1]
            t = cv2.cvtColor(stretch(crop, 0, np.percentile(crop, 99.9)), cv2.COLOR_GRAY2BGR)
            t = cv2.resize(t, (tile, tile), interpolation=cv2.INTER_AREA)
            r, q = divmod(k, cols)
            sheet[r * (tile + 18):r * (tile + 18) + tile, q * tile:(q + 1) * tile] = t
            col = (80, 220, 80) if c["kind"] == "meteor?" else (60, 140, 255)
            cv2.putText(sheet, f"{c['frame']} {c['kind'][:3]} {c['snr_flux']:.0f}",
                        (q * tile + 3, r * (tile + 18) + tile + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1)
        cv2.imwrite(os.path.join(sd, f"sheet_{s // per + 1:03d}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    main()
