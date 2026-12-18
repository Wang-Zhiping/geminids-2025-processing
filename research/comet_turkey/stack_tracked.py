#!/usr/bin/env python3
"""
Stack a tracked (equatorial mount) comet sequence into three linear layers:
  stars  - frames aligned on the stars (similarity from star lists)
  comet  - the same frames shifted further so the comet nucleus stays put (ephemeris motion via the plate solution)
  ground - frames aligned on the ground (ORB on the ground strip), lit frames left out

Linear float32 throughout. Per frame: develop (hot-pixel fix, Malvar demosaic, camera -> linear sRGB) from
pipeline/sky_stack.develop, exposure normalisation to the reference frame, a 2nd-degree background model fitted to
the sky (stars, comet and ground masked) replaced by the reference frame's background, then a warp. Stacks are
weighted (1/noise^2) sigma-clipped means, read in row bands.

Pixel coordinates: plate-solve coordinates (rawpy half size) equal the CFA half-size grid; full = 2*half + 0.5.

Usage:
  stack_tracked.py --raws R1.ARW ... --ref WZP02600 --solve WZP02600_solve.json --work DIR --tag b50
                   [--exclude-sky N ..] [--exclude-ground N ..] [--workers 4] [--phase all|prep|warp|stack]
"""
import argparse, glob, json, math, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "pipeline"))
import meteor_composite as mc                          # noqa: E402
from landscape_stack import raw_info, read_cfa         # noqa: E402
from sky_stack import develop                          # noqa: E402
sys.path.insert(0, HERE)
from comet_ephem import comet_radec                    # noqa: E402

name = lambda p: os.path.splitext(os.path.basename(p))[0]


def exif(p):
    import exifread
    with open(p, "rb") as fh:
        e = exifread.process_file(fh, details=False)
    t = datetime.strptime(str(e["EXIF DateTimeOriginal"]), "%Y:%m:%d %H:%M:%S")
    et = e["EXIF ExposureTime"].values[0]; et = float(et.num) / et.den
    iso = int(str(e["EXIF ISOSpeedRatings"]))
    return t, et, iso


# ------------------------------------------------------------------ phase 1: geometry from half-size CFA
def _prep_one(job):
    p, info, ground_x = job
    cfa = read_cfa(p, info["H"], info["W"], info["black"], info["colors"])
    H, W = info["H"], info["W"]
    half = cfa.reshape(H // 2, 2, W // 2, 2).sum(axis=(1, 3))
    st = mc.find_stars(half, n=800)
    st = st[st[:, 0] > ground_x + 150]                     # sky only (ground on the left of the sensor)
    g = cv2.normalize(cv2.GaussianBlur(half, (0, 0), 1.0), None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
    g = cv2.equalizeHist(np.ascontiguousarray(g[:, :ground_x]))
    orb = cv2.ORB_create(6000, fastThreshold=6)
    kp, de = orb.detectAndCompute(g, None)
    t, et, iso = exif(p)
    return dict(name=name(p), path=p, t=t.isoformat(), exp=et, iso=iso, stars=st.tolist(),
                kp=[k.pt for k in kp], de=de.tolist() if de is not None else None)


def match_stars(A, B):
    """similarity B->A (half px) from two star lists of a tracked mount (shifts of tens of px at most)"""
    from scipy.spatial import cKDTree
    A = np.asarray(A)[:, :2]; B = np.asarray(B)[:, :2]
    d = (A[:80, None] - B[None, :80]).reshape(-1, 2)
    q = np.round(d / 3).astype(int); u, c = np.unique(q, axis=0, return_counts=True)
    off = u[np.argmax(c)] * 3.0
    t = cKDTree(A); dd, ii = t.query(B + off, distance_upper_bound=6)
    ok = np.isfinite(dd)
    M, inl = cv2.estimateAffinePartial2D(B[ok].astype(np.float32), A[ii[ok]].astype(np.float32),
                                         method=cv2.RANSAC, ransacReprojThreshold=1.0, maxIters=5000)
    return M, int(inl.sum())


def match_ground(ka, da, kb, db):
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    m = bf.match(np.array(db, np.uint8), np.array(da, np.uint8))
    B = np.float32([kb[x.queryIdx] for x in m]); A = np.float32([ka[x.trainIdx] for x in m])
    M, inl = cv2.estimateAffinePartial2D(B, A, method=cv2.RANSAC, ransacReprojThreshold=1.5, maxIters=8000)
    return M, (int(inl.sum()) if inl is not None else 0)


def half_to_full(M):
    """affine in half-size px -> affine in full px (full = 2 half + 0.5)"""
    A = M[:, :2]; b = M[:, 2]
    return np.hstack([A, (2 * b + 0.5 * (np.ones(2) - A @ np.ones(2)))[:, None]])


# ------------------------------------------------------------------ background model
def bg_model(img, mask, deg=2, step=16):
    """per-channel polynomial background on a downsampled image, sigma-clipped; returns full-size model"""
    H, W = img.shape[:2]
    sm = cv2.resize(img, (W // step, H // step), interpolation=cv2.INTER_AREA)
    mk = cv2.resize(mask.astype(np.uint8), (W // step, H // step), interpolation=cv2.INTER_NEAREST) > 0
    yy, xx = np.mgrid[0:sm.shape[0], 0:sm.shape[1]]
    x = (xx / sm.shape[1] - 0.5) * 2; y = (yy / sm.shape[0] - 0.5) * 2
    terms = [x ** i * y ** j for i in range(deg + 1) for j in range(deg + 1 - i)]
    Afull = np.stack([t.ravel() for t in terms], 1).astype(np.float64)
    out = np.empty_like(sm)
    for c in range(3):
        v = sm[..., c].ravel().astype(np.float64); use = mk.ravel().copy()
        for _ in range(4):
            coef, *_ = np.linalg.lstsq(Afull[use], v[use], rcond=None)
            r = v - Afull @ coef; s = 1.4826 * np.median(np.abs(r[use]))
            use = mk.ravel() & (r < 2.5 * s) & (r > -4 * s)
        out[..., c] = (Afull @ coef).reshape(sm.shape[:2])
    return cv2.resize(out, (W, H), interpolation=cv2.INTER_CUBIC)


# ------------------------------------------------------------------ phase 2: develop + warp per frame
G = {}


def _init(cfg):
    G.update(cfg); G["hot"] = np.load(cfg["hotmap"]) if cfg.get("hotmap") else None
    G["flat"] = np.load(cfg["flat"]) if cfg.get("flat") else None


def _warp_one(fr):
    info = G["info"]; H, W = info["H"], info["W"]
    rgb, _ = develop(fr["path"], info, G["hot"], G["flat"])
    rgb *= np.float32(G["ref_expiso"] / (fr["exp"] * fr["iso"]))           # to reference exposure units
    # sky mask of this frame in its own coordinates: reference mask moved by the inverse star transform
    Ms = np.array(fr["M_star_full"])
    Mh = np.array(fr["M_ground_full"]) if fr.get("M_ground_full") is not None else Ms   # the horizon moves with the ground
    skym = cv2.warpAffine(G["skymask"], cv2.invertAffineTransform(Mh), (W, H), flags=cv2.INTER_NEAREST, borderValue=0) > 0
    bg = bg_model(rgb, skym)
    noise = float(np.median([1.4826 * np.median(np.abs(np.diff(rgb[::7, ::7, c][skym[::7, ::7]])))
                             for c in range(3)]) / math.sqrt(2))
    sky = rgb - bg                                                           # sky without its gradient
    star = cv2.warpAffine(sky, Ms, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
    np.save(os.path.join(G["fdir"], fr["name"] + "_star.npy"), star.astype(np.float32))
    if G.get("comet_only"):
        bgs = cv2.resize(bg, (W // 16, H // 16), interpolation=cv2.INTER_AREA)
        np.save(os.path.join(G["fdir"], fr["name"] + "_bg16.npy"), bgs)
        return fr["name"], noise
    # comet crop: star-aligned frame shifted by the comet motion since the reference time
    if not G.get("no_crop"):
        cx0, cy0, cw, ch = G["comet_box"]; dx, dy = fr["comet_shift_full"]
        Mc = np.array([[1, 0, -dx - cx0], [0, 1, -dy - cy0]], np.float64)
        com = cv2.warpAffine(star, Mc, (cw, ch), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
        np.save(os.path.join(G["fdir"], fr["name"] + "_comet.npy"), com.astype(np.float32))
    # ground: full brightness (no background removal), aligned on the ground, left strip only
    if fr.get("M_ground_full") is not None:
        gw = G["ground_w"]
        Mg = np.array(fr["M_ground_full"])
        gr = cv2.warpAffine(rgb, Mg, (gw, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
        np.save(os.path.join(G["fdir"], fr["name"] + "_ground.npy"), gr.astype(np.float32))
    bgs = cv2.resize(bg, (W // 16, H // 16), interpolation=cv2.INTER_AREA)
    np.save(os.path.join(G["fdir"], fr["name"] + "_bg16.npy"), bgs)
    return fr["name"], noise


# ------------------------------------------------------------------ phase 3: stacks
def clipped_mean(stack, w, k=3.0, iters=3):
    """stack (N, h, w, 3) with NaN for no data; weights (N,)"""
    valid = np.isfinite(stack)
    x = np.where(valid, stack, 0.0)
    w = w.astype(np.float32); ww = w[:, None, None, None] * valid
    for _ in range(iters):
        m = (x * ww).sum(0) / np.maximum(ww.sum(0), 1e-12)
        d = np.where(valid, stack - m, 0.0)
        s = np.sqrt((d * d * ww).sum(0) / np.maximum(ww.sum(0), 1e-12)) + 1e-9
        keep = valid & (np.abs(stack - m) <= k * s)
        ww = w[:, None, None, None] * keep
    m = (x * ww).sum(0) / np.maximum(ww.sum(0), 1e-12)
    n = (ww > 0).sum(0)
    return m.astype(np.float32), n.max(-1).astype(np.uint16)


def _band_job(job):
    files, w, r0, r1 = job
    blk = np.stack([np.load(f, mmap_mode="r")[r0:r1] for f in files]).astype(np.float32)
    m, n = clipped_mean(blk, w.astype(np.float32))
    return r0, m, n


def _band_job_shift(job):
    """band of the comet-aligned stack, read from the star-aligned frames: each frame moved by -shift (sub-pixel)"""
    files, w, shifts, r0, r1, H, W = job
    pad = 8; a0, a1 = max(0, r0 - pad), min(H, r1 + pad)
    out = []
    for f, (dx, dy) in zip(files, shifts):
        b = np.ascontiguousarray(np.load(f, mmap_mode="r")[a0:a1]).astype(np.float32)
        M = np.array([[1, 0, -dx], [0, 1, -dy - (r0 - a0)]], np.float64)
        out.append(cv2.warpAffine(b, M, (W, r1 - r0), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan))
    m, n = clipped_mean(np.stack(out), w.astype(np.float32))
    return r0, m, n


def stack_comet_full(files, w, shifts, band=16, workers=4):
    first = np.load(files[0], mmap_mode="r"); H, W = first.shape[:2]
    out = np.empty((H, W, 3), np.float32); cnt = np.empty((H, W), np.uint16)
    jobs = [(files, w, shifts, r0, min(H, r0 + band), H, W) for r0 in range(0, H, band)]
    with ProcessPoolExecutor(workers) as ex:
        for r0, m, n in ex.map(_band_job_shift, jobs):
            out[r0:r0 + len(m)], cnt[r0:r0 + len(m)] = m, n
    return out, cnt


def stack_files_parallel(files, w, band=16, workers=4):
    first = np.load(files[0], mmap_mode="r"); H, W = first.shape[:2]
    out = np.empty((H, W, 3), np.float32); cnt = np.empty((H, W), np.uint16)
    jobs = [(files, w, r0, min(H, r0 + band)) for r0 in range(0, H, band)]
    with ProcessPoolExecutor(workers) as ex:
        for r0, m, n in ex.map(_band_job, jobs):
            out[r0:r0 + len(m)], cnt[r0:r0 + len(m)] = m, n
    return out, cnt


def stack_files(files, w, band=48):
    first = np.load(files[0], mmap_mode="r"); H, W = first.shape[:2]
    out = np.empty((H, W, 3), np.float32); cnt = np.empty((H, W), np.uint16)
    for r0 in range(0, H, band):
        r1 = min(H, r0 + band)
        blk = np.stack([np.load(f, mmap_mode="r")[r0:r1] for f in files]).astype(np.float32)
        out[r0:r1], cnt[r0:r1] = clipped_mean(blk, w)
    return out, cnt


def save_tif32(path, img):
    import tifffile
    tifffile.imwrite(path, img.astype(np.float32), photometric="rgb", compression="zlib")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raws", nargs="+", required=True); ap.add_argument("--ref", required=True)
    ap.add_argument("--solve", required=True); ap.add_argument("--work", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--hotmap"); ap.add_argument("--flat", help="CFA flat .npy (flat_tracked.py)"); ap.add_argument("--frames-dir", help="where the per-frame .npy go (default WORK/TAG/frames)"); ap.add_argument("--utc-offset", type=float, default=8.0, help="camera clock - UTC, hours")
    ap.add_argument("--exclude-sky", nargs="*", default=[]); ap.add_argument("--exclude-ground", nargs="*", default=[])
    ap.add_argument("--ground-x", type=int, default=0, help="half px: ground strip is x < this (0 = auto)")
    ap.add_argument("--ground-w", type=int, default=0, help="full px width of the ground layer (0 = strip + 600; larger to include the tree)")
    ap.add_argument("--no-comet-crop", action="store_true", help="skip the per-frame comet crop (the full-frame comet stack replaces it)")
    ap.add_argument("--comet-box", nargs=4, type=int, help="full px x0 y0 w h of the comet crop (default: auto)")
    ap.add_argument("--workers", type=int, default=3); ap.add_argument("--comet-only", action="store_true", help="write only the star-aligned frames (enough for the full-frame comet stack)"); ap.add_argument("--phase", default="all")
    a = ap.parse_args()
    wd = os.path.join(a.work, a.tag); fdir = a.frames_dir or os.path.join(wd, "frames"); os.makedirs(fdir, exist_ok=True); os.makedirs(wd, exist_ok=True)
    raws = sorted(a.raws, key=name); info = raw_info(raws[0]); H, W = info["H"], info["W"]
    geo_p = os.path.join(wd, "geometry.json")

    # ---------------- sky mask & ground column from the reference frame
    ref_path = [p for p in raws if name(p) == a.ref][0]
    cfa = read_cfa(ref_path, H, W, info["black"], info["colors"]); half = cfa.reshape(H // 2, 2, W // 2, 2).sum(axis=(1, 3))
    sm = cv2.GaussianBlur(half, (0, 0), 6)
    # horizon per row: strongest dark->bright step (ground on the left, sky on the right) in the left 60 %,
    # smoothed along the rows; sky = right of it, minus objects much darker than the sky of that row (the tree)
    Wh = W // 2
    s8 = cv2.GaussianBlur(np.log(np.clip(half, 1, None)), (0, 0), 8)
    gx = cv2.Sobel(s8, cv2.CV_32F, 1, 0, ksize=5)[:, : int(Wh * 0.6)]
    hz = cv2.medianBlur(np.argmax(gx, axis=1).astype(np.float32).reshape(-1, 1), 5).ravel()
    hz = np.convolve(np.pad(hz, 60, mode="edge"), np.ones(121) / 121, mode="same")[60:-60]
    xs = np.arange(Wh)[None, :]
    skyh = (xs > hz[:, None] + 40)
    rowsky = np.array([np.median(sm[i, int(hz[i]) + 300:int(hz[i]) + 900]) for i in range(sm.shape[0])])
    near = xs < hz[:, None] + 750                                   # the tree stands within ~700 half px of the horizon
    skyh &= ~near | (sm > 0.85 * rowsky[:, None])
    skyh = cv2.erode(skyh.astype(np.uint8), np.ones((9, 9), np.uint8))
    ground_x = a.ground_x or int(np.percentile(hz, 5)) - 150
    skymask_full = cv2.resize(skyh * 255, (W, H), interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(os.path.join(wd, "skymask_ref_half.png"), skyh * 255)            # reference frame, half px (for the layer export)
    chk = cv2.cvtColor(cv2.normalize(np.sqrt(np.clip(sm, 0, None)), None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U), cv2.COLOR_GRAY2BGR)
    chk[skyh > 0, 2] = 255; cv2.line(chk, (ground_x, 0), (ground_x, chk.shape[0] - 1), (0, 255, 255), 3)
    cv2.imwrite(os.path.join(wd, "check_skymask_ground_strip.jpg"), cv2.resize(chk, None, fx=0.4, fy=0.4))

    if a.phase in ("all", "prep") or not os.path.exists(geo_p):
        t0 = time.time()
        with ProcessPoolExecutor(a.workers) as ex:
            P = list(ex.map(_prep_one, [(p, info, ground_x) for p in raws]))
        R = {p["name"]: p for p in P}; ref = R[a.ref]
        J = json.load(open(a.solve)); Rc = np.array(J["R_cam_to_cel"]); L = J["lens"]
        mc.set_lens(L["k1"], L["k2"])
        def pix_of(ra, de):
            v = np.array([[math.cos(math.radians(de)) * math.cos(math.radians(ra)),
                           math.cos(math.radians(de)) * math.sin(math.radians(ra)), math.sin(math.radians(de))]])
            return mc.to_pix((Rc.T @ v.T).T, L["focal_px"], L["cx"], L["cy"])[0]
        tref = datetime.fromisoformat(ref["t"]) + timedelta(seconds=ref["exp"] / 2) - timedelta(hours=a.utc_offset)
        p_ref = pix_of(*comet_radec(tref)[:2])
        frames = []
        for p in P:
            Ms, ns = match_stars(ref["stars"], p["stars"]) if p is not ref else (np.array([[1., 0, 0], [0, 1, 0]]), len(p["stars"]))
            if p is ref:
                Mg, ng = np.array([[1., 0, 0], [0, 1, 0]]), len(p["kp"])
            else:
                Mg, ng = match_ground(ref["kp"], ref["de"], p["kp"], p["de"])
            t = datetime.fromisoformat(p["t"]) + timedelta(seconds=p["exp"] / 2) - timedelta(hours=a.utc_offset)
            dc = (pix_of(*comet_radec(t)[:2]) - p_ref) * 2                      # comet motion vs stars, full px
            frames.append(dict(name=p["name"], path=p["path"], t=p["t"], exp=p["exp"], iso=p["iso"],
                               M_star_full=half_to_full(Ms).tolist(), star_inliers=ns,
                               M_ground_full=(half_to_full(Mg).tolist() if Mg is not None and ng >= 40 else None), ground_inliers=ng,
                               comet_shift_full=dc.tolist()))
        geo = dict(ref=a.ref, ref_expiso=ref["exp"] * ref["iso"], ground_x_half=ground_x, comet_ref_half=p_ref.tolist(),
                   frames=frames, prep_seconds=time.time() - t0)
        json.dump(geo, open(geo_p, "w"), indent=1)
        print(f"prep: {len(frames)} frames in {time.time() - t0:.0f}s; ground strip x<{ground_x} half px; comet ref (half px) {p_ref.round(1)}")
        for f in frames:
            print(f"  {f['name']} stars {f['star_inliers']:4d} ground {f['ground_inliers']:4d} comet shift {np.round(f['comet_shift_full'], 1)}")
    geo = json.load(open(geo_p))
    cxh, cyh = geo["comet_ref_half"]; cx, cy = 2 * cxh + 0.5, 2 * cyh + 0.5
    box = a.comet_box or [int(cx - 900), int(cy - 1300), 3600, 2600]           # tail runs towards +x on the sensor
    box[0] = max(0, box[0]); box[1] = max(0, box[1]); box[2] = min(box[2], W - box[0]); box[3] = min(box[3], H - box[1])
    ground_w = min(W, a.ground_w or 2 * geo["ground_x_half"] + 600)

    if a.phase in ("all", "warp"):
        t0 = time.time()
        cfg = dict(info=info, hotmap=a.hotmap, flat=a.flat, comet_only=a.comet_only, no_crop=a.no_comet_crop, ref_expiso=geo["ref_expiso"], fdir=fdir, skymask=skymask_full,
                   comet_box=box, ground_w=ground_w)
        todo = [f for f in geo["frames"]]
        with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(cfg,)) as ex:
            res = dict(ex.map(_warp_one, todo))
        for f in geo["frames"]:
            f["noise"] = res[f["name"]]
        geo["warp_seconds"] = time.time() - t0; json.dump(geo, open(geo_p, "w"), indent=1)
        print(f"warp: {len(todo)} frames in {time.time() - t0:.0f}s")

    if a.phase == "cometfull":
        t0 = time.time(); fr = [f for f in geo["frames"] if f["name"] not in a.exclude_sky]
        fl = [os.path.join(fdir, f["name"] + "_star.npy") for f in fr]; w = np.array([1 / f["noise"] ** 2 for f in fr])
        img, cnt = stack_comet_full(fl, w, [f["comet_shift_full"] for f in fr])
        bg_ref = cv2.resize(np.load(os.path.join(fdir, a.ref + "_bg16.npy")), (W, H), interpolation=cv2.INTER_CUBIC)
        save_tif32(os.path.join(wd, f"{a.tag}_cometfull_linear32.tif"), img + bg_ref)
        np.save(os.path.join(wd, f"{a.tag}_cometfull_count.npy"), cnt)
        print(f"comet (full frame): {len(fl)} frames in {time.time() - t0:.0f}s")

    if a.phase in ("all", "stack", "stackp"):
        par = a.phase == "stackp"; suf = "_p" if par else ""
        t0 = time.time()
        fr = geo["frames"]
        def files(kind, excl):
            sel = [f for f in fr if f["name"] not in excl and (kind != "ground" or f.get("M_ground_full"))]
            return [os.path.join(fdir, f["name"] + f"_{kind}.npy") for f in sel], np.array([1 / f["noise"] ** 2 for f in sel])
        bg_ref = np.load(os.path.join(fdir, a.ref + "_bg16.npy")); bg_ref = cv2.resize(bg_ref, (W, H), interpolation=cv2.INTER_CUBIC)
        out = {}
        for kind, excl in (("star", a.exclude_sky), ("comet", a.exclude_sky), ("ground", a.exclude_ground)):
            fl, w = files(kind, excl)
            if not all(os.path.exists(f) for f in fl):
                print(f"stack {kind}: per-frame files missing, skipped"); continue
            img, cnt = stack_files_parallel(fl, w) if par else stack_files(fl, w)
            if kind == "star":
                img = img + bg_ref                                              # put the reference sky background back
            elif kind == "comet":
                x0, y0, cw, ch = box; img = img + bg_ref[y0:y0 + ch, x0:x0 + cw]
            save_tif32(os.path.join(wd, f"{a.tag}_{kind}{suf}_linear32.tif"), img)
            np.save(os.path.join(wd, f"{a.tag}_{kind}{suf}_count.npy"), cnt)
            out[kind] = dict(frames=len(fl), exposure_s=float(sum(f["exp"] for f in fr if f["name"] not in excl)),
                             count_min=int(cnt[np.isfinite(img[..., 0])].min()) if cnt.size else 0, count_max=int(cnt.max()))
            print(f"stack {kind}: {len(fl)} frames -> {a.tag}_{kind}_linear32.tif  coverage {out[kind]['count_min']}-{out[kind]['count_max']}")
        geo["stacks"] = out; geo["comet_box_full"] = box; geo["stack_seconds"] = time.time() - t0
        json.dump(geo, open(geo_p.replace(".json", f"{suf}_stacked.json"), "w"), indent=1)
        print(f"stack: {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
