#!/usr/bin/env python3
"""
Lossless landscape (foreground) stack for a fixed tripod, plus a mountain-only cut-out.

No registration (the ground does not move), so nothing is resampled:
  1. every RAW -> CFA (Bayer) float32, black-subtracted, written to an on-disk memmap
  2. per-frame normalisation on the ground region (additive+scale, or multiplicative for exposure ramps)
  3. winsorized sigma-clipping per pixel in float64, noise-weighted mean          (Siril-style)
  4. cosmetic correction of hot pixels on the stacked CFA
  5. white balance (as shot) + Menon (2007) demosaic in float64, camera RGB -> linear sRGB (no clipping)
  6. skyline cut-out: textured ground vs smooth sky -> horizon line -> guided-filter alpha at full res
Outputs (float32 TIFF, linear): <name>_rgb_f32.tif, <name>_rgba_f32.tif (straight alpha),
<name>_alpha16.png, <name>_preview.jpg, <name>_info.json

Usage:
  python landscape_stack.py --dirs D1 [D2 ..] --first NKO_6037 --last NKO_6038 --name nikon_2254 --out OUTDIR
         [--norm addscale|mult] [--exp 8] [--workers 3]
"""
import argparse, glob, json, math, os, time
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

XYZ_FROM_SRGB = np.array([[0.4124564, 0.3575761, 0.1804375],
                          [0.2126729, 0.7151522, 0.0721750],
                          [0.0193339, 0.1191920, 0.9503041]])


# ------------------------------------------------------------------ raw access
def raw_info(path):
    import rawpy
    with rawpy.imread(path) as r:
        a = r.raw_image_visible
        rows = np.nonzero(a.max(axis=1) > 0)[0]; cols = np.nonzero(a.max(axis=0) > 0)[0]
        H = (rows[-1] + 1) // 2 * 2; W = (cols[-1] + 1) // 2 * 2          # drop all-zero sensor border
        pat = r.raw_pattern.tolist(); desc = r.color_desc.decode()
        return dict(H=int(H), W=int(W), pattern="".join(desc[pat[i][j]] for i in range(2) for j in range(2)).replace("G", "G"),
                    colors=r.raw_colors_visible[:2, :2].tolist(), black=[float(x) for x in r.black_level_per_channel],
                    white=float(r.white_level), wb=[float(x) for x in r.camera_whitebalance],
                    cam_xyz=np.asarray(r.rgb_xyz_matrix[:3], float).tolist())


def read_cfa(path, H, W, black, colors):
    import rawpy
    with rawpy.imread(path) as r:
        a = r.raw_image_visible[:H, :W].astype(np.float32)
    for i in range(2):
        for j in range(2):
            a[i::2, j::2] -= black[colors[i][j]]
    return a


def exposure_of(path):
    import exifread
    with open(path, "rb") as fh:
        e = exifread.process_file(fh, details=False, stop_tag="EXIF ExposureTime")
    v = e.get("EXIF ExposureTime")
    return float(v.values[0].num) / v.values[0].den if v else None


# ------------------------------------------------------------------ skyline
def coarse_ground(Lhalf):
    """per-column horizon row (half-size coords). Ground = pixels that are textured OR deviate from a
    smooth sky model (2-D polynomial fitted to the current sky estimate); keep what connects to the bottom."""
    from scipy.ndimage import median_filter
    h, w = Lhalf.shape
    sc = 800 / w
    small = cv2.resize(Lhalf, (800, int(h * sc)), interpolation=cv2.INTER_AREA)
    lg = np.log(np.clip(small, 1e-6, None) + np.percentile(small, 50) * 0.05)
    lg = median_filter(lg, size=5)
    hs, ws = lg.shape
    yy, xx = np.mgrid[0:hs, 0:ws] / np.array([hs, ws])[:, None, None]
    A = np.stack([np.ones_like(xx), xx, yy, xx * xx, xx * yy, yy * yy, xx ** 3, yy ** 3, xx * xx * yy, xx * yy * yy], -1).reshape(-1, 10)
    mu = cv2.blur(lg, (9, 9)); tex = np.sqrt(np.clip(cv2.blur(lg * lg, (9, 9)) - mu * mu, 0, None))
    sky = np.zeros((hs, ws), bool); sky[: hs // 6] = True
    for _ in range(4):
        coef, *_ = np.linalg.lstsq(A[sky.ravel()], lg.ravel()[sky.ravel()], rcond=None)
        dev = np.abs(lg - (A @ coef).reshape(hs, ws))
        sd = 1.4826 * np.median(np.abs(dev[sky] - np.median(dev[sky]))) + 1e-6
        ts = np.median(tex[sky]) + 6 * 1.4826 * np.median(np.abs(tex[sky] - np.median(tex[sky])))
        g = (dev > np.median(dev[sky]) + 6 * sd) | (tex > ts)
        g = cv2.morphologyEx(g.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(g)
        keep = [i for i in range(1, n) if st[i, cv2.CC_STAT_TOP] + st[i, cv2.CC_STAT_HEIGHT] >= hs - 2]
        ground = np.isin(lab, keep)
        top = np.where(ground.any(0), np.argmax(ground, axis=0), hs).astype(np.float64)
        top = median_filter(top, size=5, mode="nearest")
        sky = np.arange(hs)[:, None] < (top[None, :] - 6)
    return np.interp(np.arange(w), (np.arange(ws) + 0.5) / sc - 0.5, top / sc)       # half-size rows


def refine_ridge(lum, ridge0, band=70, jump=12, smooth=0.04):
    """dynamic-programming skyline: in a band around ridge0 follow the strongest sky->ground edge,
    one row per column, limited jumps between columns. lum: full-res luminance."""
    H, W = lum.shape
    g = np.log(np.clip(lum, 1e-9, None) + np.percentile(lum, 20) * 0.1).astype(np.float32)
    g = cv2.medianBlur(g, 5); g = cv2.GaussianBlur(g, (0, 0), 1.5)
    gy = np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
    gx = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3))
    edge = np.hypot(gx, gy)
    offs = np.arange(-band, band + 1)
    rows = np.clip(np.round(ridge0)[None, :].astype(int) + offs[:, None], 0, H - 1)      # (B, W)
    cost = -edge[rows, np.arange(W)[None, :]]
    cost /= (np.abs(cost).max() + 1e-9)
    B = len(offs)
    acc = cost[:, 0].copy(); back = np.zeros((B, W), np.int16)
    for x in range(1, W):
        best = np.full(B, np.inf); arg = np.zeros(B, np.int16)
        d0 = rows[:, x - 1]
        for d in range(-jump, jump + 1):
            # candidate previous index whose absolute row differs by d
            prev_idx = np.clip(np.searchsorted(d0, rows[:, x] - d), 0, B - 1)
            ok = d0[prev_idx] == rows[:, x] - d
            c = np.where(ok, acc[prev_idx] + smooth * abs(d), np.inf)
            upd = c < best
            best[upd] = c[upd]; arg[upd] = prev_idx[upd]
        acc = best + cost[:, x]; back[:, x] = arg
    path = np.zeros(W, int); k = int(np.argmin(acc))
    for x in range(W - 1, -1, -1):
        path[x] = rows[k, x]; k = back[k, x]
    return path.astype(np.float32)


def guided_filter(I, p, r, eps):
    k = (2 * r + 1, 2 * r + 1)
    mI = cv2.blur(I, k); mp = cv2.blur(p, k)
    cIp = cv2.blur(I * p, k) - mI * mp; vI = cv2.blur(I * I, k) - mI * mI
    a = cIp / (vI + eps); b = mp - a * mI
    return cv2.blur(a, k) * I + cv2.blur(b, k)


def fine_alpha(lum, ridge, choke=1.5, band=8):
    """anti-aliased ground alpha below the skyline, softened edge-aware in a narrow band,
    pulled in by `choke` px so no sky halo is left on the mountain."""
    H, W = lum.shape
    rows = np.arange(H, dtype=np.float32)[:, None]
    hard = np.clip(rows - (ridge[None, :] + choke) + 0.5, 0, 1).astype(np.float32)
    g = np.log(np.clip(lum, 1e-9, None) + np.percentile(lum, 20) * 0.1).astype(np.float32)
    g = (g - g.min()) / (np.ptp(g) + 1e-9)
    a = guided_filter(cv2.medianBlur(g, 3), hard, 3, 1e-4)
    inband = np.abs(rows - ridge[None, :]) <= band
    return np.where(inband, np.clip(a, 0, 1), hard).astype(np.float32)


# ------------------------------------------------------------------ stacking
def winsor_mean(block, w, k=3.0, iters=3):
    """block: (N, r, c) float32 normalised; w: (N,) weights. returns float64 (r, c), rejected fraction."""
    x = block.astype(np.float64)
    c = np.median(x, axis=0)
    s = 1.4826 * np.median(np.abs(x - c), axis=0) + 1e-12
    for _ in range(iters):
        wz = np.clip(x, c - 1.5 * s, c + 1.5 * s)
        c = wz.mean(axis=0)
        s = 1.134 * wz.std(axis=0) + 1e-12
    keep = np.abs(x - c) <= k * s
    ww = keep * w[:, None, None]
    out = (x * ww).sum(0) / np.maximum(ww.sum(0), 1e-12)
    out = np.where(ww.sum(0) > 0, out, c)
    return out, 1 - keep.mean()


def hot_map(paths, H, W, black, colors, k=5.0, frac=0.9):
    """sensor defects: pixels that exceed their same-colour 3x3 median by > k sigma (sigma = that
    frame's own residual noise) in at least `frac` of many frames taken at different pointings.
    Scene detail moves between pointings, a hot pixel does not."""
    from scipy.ndimage import median_filter
    cnt = np.zeros((H, W), np.uint16)
    for p in paths:
        a = read_cfa(p, H, W, black, colors)
        for i in range(2):
            for j in range(2):
                q = a[i::2, j::2]
                r = q - median_filter(q, size=3, mode="mirror")
                s = 1.4826 * np.median(np.abs(r[::7, ::7])) + 1e-9
                cnt[i::2, j::2] += (r > k * s)
    return cnt >= max(1, int(frac * len(paths)))


def cosmetic(cfa, hot):
    """replace each listed hot pixel by the median of its 8 same-colour neighbours (2 px apart)."""
    out = cfa.copy()
    ys, xs = np.nonzero(hot)
    H, W = cfa.shape
    nb = []
    for dy in (-2, 0, 2):
        for dx in (-2, 0, 2):
            if dy or dx:
                nb.append(cfa[np.clip(ys + dy, 0, H - 1) // 1, np.clip(xs + dx, 0, W - 1)])
    out[ys, xs] = np.median(np.stack(nb), axis=0)
    return out, int(len(ys))


def _load(job):
    i, path, mm_path, shape, H, W, y0, black, colors = job
    a = read_cfa(path, H, W, black, colors)[y0:]
    mm = np.memmap(mm_path, dtype=np.float32, mode="r+", shape=shape)
    mm[i] = a; mm.flush(); del mm
    return i


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--first", required=True); ap.add_argument("--last", required=True)
    ap.add_argument("--name", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--norm", choices=["addscale", "mult"], default="addscale")
    ap.add_argument("--exp", type=float, default=None, help="keep only this exposure time (s)")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--margin", type=int, default=300, help="rows kept above the highest skyline point")
    ap.add_argument("--keep-memmap", action="store_true")
    ap.add_argument("--hot-from", nargs="+", default=None, help="folders whose frames (other pointings) build the hot-pixel map")
    ap.add_argument("--hot-cache", default=None)
    ap.add_argument("--choke", type=float, default=1.5)
    a = ap.parse_args()
    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    files = sorted({f for d in a.dirs for f in glob.glob(os.path.join(d, "*"))
                    if f.lower().endswith((".nef", ".arw")) and a.first <= os.path.splitext(os.path.basename(f))[0] <= a.last},
                   key=os.path.basename)
    if a.exp:
        files = [f for f in files if abs((exposure_of(f) or 0) - a.exp) < 1e-3]
    N = len(files)
    info = raw_info(files[0]); H, W = info["H"], info["W"]
    print(f"{a.name}: {N} frames, sensor {W}x{H}, pattern {info['pattern']}")

    # coarse skyline from a quick mean of up to 5 frames (half-size bins)
    pick = [files[i] for i in np.linspace(0, N - 1, min(5, N)).astype(int)]
    Lh = np.mean([read_cfa(p, H, W, info["black"], info["colors"]).reshape(H // 2, 2, W // 2, 2).sum(axis=(1, 3)) for p in pick], axis=0)
    ridge_half = coarse_ground(Lh)
    y0 = max(0, int(ridge_half.min() * 2) - a.margin) // 2 * 2
    h = H - y0
    print(f"   ground region rows {y0}..{H} ({100 * h / H:.0f}% of frame)")

    # 1. CFA memmap
    mm_path = os.path.join(a.out, f"{a.name}_cfa_stack.f32")
    shape = (N, h, W)
    np.memmap(mm_path, dtype=np.float32, mode="w+", shape=shape).flush()
    jobs = [(i, f, mm_path, shape, H, W, y0, info["black"], info["colors"]) for i, f in enumerate(files)]
    with ProcessPoolExecutor(a.workers) as ex:
        for k, _ in enumerate(ex.map(_load, jobs)):
            if (k + 1) % 50 == 0 or k + 1 == N:
                print(f"   read {k + 1}/{N}  ({time.time() - t0:.0f}s)", flush=True)
    mm = np.memmap(mm_path, dtype=np.float32, mode="r", shape=shape)

    # 2. normalisation stats on the ground, per Bayer channel
    rows_full = np.arange(y0, H)[:, None]
    gmask = rows_full >= (np.repeat(ridge_half, 2)[None, :W] * 2 + 40)
    med = np.zeros((N, 2, 2)); sc = np.zeros((N, 2, 2))
    for n in range(N):
        fr = mm[n]
        for i in range(2):
            for j in range(2):
                v = fr[i::2, j::2][gmask[i::2, j::2]][::7].astype(np.float64)
                med[n, i, j] = np.median(v); sc[n, i, j] = 1.4826 * np.median(np.abs(v - med[n, i, j])) + 1e-9
    ref = N // 2
    if a.norm == "mult":
        gain = med[ref] / np.maximum(med, 1e-9); off = np.zeros_like(gain)
    else:
        gain = sc[ref] / sc; off = med[ref] - med * gain
    noise = (sc * gain).mean(axis=(1, 2))
    weights = 1.0 / noise ** 2; weights /= weights.mean()

    # 3. stack in row blocks
    res = np.zeros((h, W), np.float64)
    blk = max(8, int(2.0e8 / (N * W)) // 2 * 2)
    rej = []
    for r0 in range(0, h, blk):
        r1 = min(h, r0 + blk)
        x = np.array(mm[:, r0:r1, :], dtype=np.float32)
        for i in range(2):
            for j in range(2):
                ii = (i - r0) % 2          # r0 is even, kept for clarity
                x[:, ii::2, j::2] = x[:, ii::2, j::2] * gain[:, i, j, None, None] + off[:, i, j, None, None]
        if N >= 5:
            out, rf = winsor_mean(x, weights); rej.append(rf)
        else:
            out = (x.astype(np.float64) * weights[:, None, None]).sum(0) / weights.sum()
        res[r0:r1] = out
    del mm
    if not a.keep_memmap:
        os.remove(mm_path)
    print(f"   stacked ({time.time() - t0:.0f}s), rejected {100 * np.mean(rej) if rej else 0:.2f}% of samples")

    # 4. cosmetic (hot pixel map from many frames of the whole night)
    hc = a.hot_cache or os.path.join(a.out, f"hotmap_{W}x{H}.npy")
    if os.path.exists(hc):
        hot = np.load(hc)
    else:
        pool = sorted({f for d in (a.hot_from or a.dirs) for f in glob.glob(os.path.join(d, "*")) if f.lower().endswith((".nef", ".arw"))})
        sel = [pool[i] for i in np.linspace(0, len(pool) - 1, min(60, len(pool))).astype(int)]
        hot = hot_map(sel, H, W, info["black"], info["colors"]); np.save(hc, hot)
    res, nhot = cosmetic(res, hot[y0:])
    print(f"   hot pixels fixed: {nhot}")

    # 5. WB + demosaic + colour
    from colour_demosaicing import demosaicing_CFA_Bayer_Menon2007
    wb = np.array(info["wb"], float); wbm = {c: wb[k] / wb[1] for k, c in enumerate("RGBG")}
    pat = info["pattern"]
    rng = info["white"] - float(np.mean(info["black"]))
    cfa = res / rng
    for i in range(2):
        for j in range(2):
            cfa[i::2, j::2] *= wbm[pat[2 * i + j]]
    rgb_cam = demosaicing_CFA_Bayer_Menon2007(cfa, pattern=pat if y0 % 2 == 0 else pat[2:] + pat[:2])
    cam_rgb = np.array(info["cam_xyz"]) @ XYZ_FROM_SRGB
    cam_rgb /= cam_rgb.sum(axis=1, keepdims=True)
    srgb = rgb_cam @ np.linalg.inv(cam_rgb).T
    print(f"   demosaiced ({time.time() - t0:.0f}s)")

    # 6. cut-out at full resolution
    full = np.zeros((H, W, 3), np.float32); full[y0:] = srgb
    lum = full.mean(2)
    ridge_full = np.interp(np.arange(W), np.arange(W // 2) * 2 + 0.5, ridge_half * 2).astype(np.float32)
    lum_f = np.where(lum > 0, lum, np.median(lum[y0:]))
    ridge_full = refine_ridge(lum_f, ridge_full)
    alpha = fine_alpha(lum_f, ridge_full, choke=a.choke)
    np.save(os.path.join(a.out, f"{a.name}_skyline_rows.npy"), ridge_full)
    alpha[:y0] = 0

    import tifffile
    tifffile.imwrite(os.path.join(a.out, f"{a.name}_rgb_f32.tif"), full, photometric="rgb")
    tifffile.imwrite(os.path.join(a.out, f"{a.name}_rgba_f32.tif"), np.dstack([full, alpha]).astype(np.float32),
                     photometric="rgb", extrasamples=["unassalpha"])
    cv2.imwrite(os.path.join(a.out, f"{a.name}_alpha16.png"), (alpha * 65535).astype(np.uint16))
    # preview: ground stretched, sky dark grey
    g = full[alpha > 0.5]
    lo = np.percentile(g, 1, axis=0); hi = np.percentile(g, 99.5, axis=0)
    d = np.arcsinh(np.clip((full - lo) / (hi - lo), 0, None) * 6) / np.arcsinh(6)
    d = d * alpha[..., None] + 0.12 * (1 - alpha[..., None])
    im = (np.clip(d, 0, 1) * 255).astype(np.uint8)[..., ::-1]
    cv2.imwrite(os.path.join(a.out, f"{a.name}_preview.jpg"),
                cv2.resize(im, (1600, int(1600 * H / W)), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 90])
    json.dump(dict(frames=[os.path.basename(f) for f in files], norm=a.norm, weights=weights.round(3).tolist(),
                   rows=[y0, H], hot_pixels=nhot, white_balance=info["wb"], pattern=pat,
                   rejected_pct=float(100 * np.mean(rej)) if rej else 0, seconds=round(time.time() - t0)),
              open(os.path.join(a.out, f"{a.name}_info.json"), "w"), indent=1)
    print(f"   done in {time.time() - t0:.0f}s -> {a.out}")


if __name__ == "__main__":
    main()
