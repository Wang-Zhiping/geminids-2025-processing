#!/usr/bin/env python3
"""
Full-resolution float32 meteor layer, star-aligned onto a sky-stack canvas (black background, additive).

extract : for every meteor frame
            develop (same float32 pipeline as sky_stack: hot pixels, flat, WB, Malvar, sRGB)
            -> its neighbours (+-1, +-2 frames, same exposure, no meteor) registered onto it by star rotation
            -> meteor = frame - median(neighbours)   (stars and sky cancel, the meteor stays)
            -> kept only inside a feathered band around the detected streak where there is signal
            -> Lanczos-4 resampled onto the canvas of a sky stack (canvas.json written by sky_stack warp)
          one small piece per meteor frame is saved (pieces/<name>.npy + .json), so meteors can be
          dropped later without recomputing.
compose : sum of the pieces (minus --drop) -> linear float32 TIFF for each view, x gain, plus previews.

Usage:
  python meteor_layer.py extract --work W --dirs D.. --canvas TMP/canvas.json --lens L --hot H --flat F --out O
  python meteor_layer.py compose --out O --canvas TMP/canvas.json --sky SKY.tif --name view1 [--crop-frame]
                                 [--drop NKO_5936 NKO_7387] [--gain 1.0]
"""
import argparse, glob, json, os, re, time
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

import meteor_composite as mc
from landscape_stack import raw_info
from sky_stack import develop, _cached

DEFAULT_DROP = ["NKO_5936", "NKO_7387"]          # direction does not point back to the radiant (sporadic)


def pix_map(Rsrc, Rdst, x0, y0, w, h, F, CX, CY, step=4, src=None):
    """Map for a dst-camera region (x0,y0,w,h) -> pixel coords in the src camera (both full-res).
    F, CX, CY (and the lens set with mc.set_lens) are the dst camera's; `src` = dict(F, CX, CY, k1, k2)
    when the src camera is a different one (e.g. Sony frames onto the Nikon canvas)."""
    gx = np.arange(0, w + step, step, dtype=np.float64); gy = np.arange(0, h + step, step, dtype=np.float64)
    GX, GY = np.meshgrid(gx, gy)
    v = mc.to_vec(np.column_stack([GX.ravel() + x0, GY.ravel() + y0]), F, CX, CY)
    u = (Rsrc.T @ (Rdst @ v.T)).T
    front = u[:, 2] > 0.05
    if src is None:
        p = mc.to_pix(np.where(front[:, None], u, 1), F, CX, CY)
    else:
        keep = dict(mc.LENS); mc.set_lens(src["k1"], src["k2"])
        p = mc.to_pix(np.where(front[:, None], u, 1), src["F"], src["CX"], src["CY"])
        mc.set_lens(keep["k1"], keep["k2"])
    p[~front] = -1e4
    mx = p[:, 0].reshape(GX.shape); my = p[:, 1].reshape(GX.shape)
    def lin(n, nmax):
        pos = np.arange(n, dtype=np.float64) / step
        i = np.clip(np.floor(pos).astype(int), 0, nmax - 2); return i, pos - i
    ix, fx = lin(w, len(gx)); iy, fy = lin(h, len(gy))
    def up(m):
        r = m[:, ix] * (1 - fx) + m[:, ix + 1] * fx
        return (r[iy] * (1 - fy)[:, None] + r[iy + 1] * fy[:, None]).astype(np.float32)
    mx, my = up(mx), up(my)
    return mx, my


def remap3(img, mx, my, interp=cv2.INTER_LANCZOS4):
    out = np.empty(mx.shape + (3,), np.float32)
    for c in range(3):
        out[..., c] = cv2.remap(img[..., c], mx, my, interp, borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
    return out


def _extract_one(job):
    (name, path, nbrs, streaks, Rm, canvas, lens, info, calib, out) = job[:10]
    cross = job[10] if len(job) > 10 else None     # dict(T, lens): frame from another camera
    pp = os.path.join(out, "pieces", name + ".json")
    if os.path.exists(pp):
        return json.load(open(pp))
    t0 = time.time(); cv2.setNumThreads(1)
    mc.set_lens(lens["k1"], lens["k2"])
    f, cx, cy = lens["focal_px"], lens["cx"], lens["cy"]
    F, CX, CY = 2 * f, 2 * cx + 0.5, 2 * cy + 0.5
    H, W = info["H"], info["W"]
    hot = _cached(calib.get("hot")); flat = _cached(calib.get("flat"))
    img, half = develop(path, info, hot, flat)
    st_m = mc.find_stars(half)
    # streak band in full-res pixels (half-size detections: x_full = 2 x + 0.5)
    band = np.zeros((H, W), np.uint8)
    segs = []
    for s in streaks:
        p1 = 2 * np.array(s["p1"]) + 0.5; p2 = 2 * np.array(s["p2"]) + 0.5
        d = (p2 - p1) / (np.linalg.norm(p2 - p1) + 1e-9); L = np.linalg.norm(p2 - p1)
        a_, b_ = p1 - d * (0.15 * L + 20), p2 + d * (0.15 * L + 20)
        cv2.line(band, tuple(np.round(a_).astype(int)), tuple(np.round(b_).astype(int)), 255, 60)
        segs.append([a_.tolist(), b_.tolist()])
    ys, xs = np.nonzero(band)
    x0, x1 = max(xs.min() - 40, 0), min(xs.max() + 41, W); y0, y1 = max(ys.min() - 40, 0), min(ys.max() + 41, H)
    rw, rh = x1 - x0, y1 - y0
    reg = img[y0:y1, x0:x1].copy()
    # neighbours registered onto this frame (small region only)
    bgs, used = [], []
    for npath in nbrs:
        nimg, nhalf = develop(npath, info, hot, flat)
        Rrel, inf = mc.match_rotation(st_m, mc.find_stars(nhalf), f, cx, cy)
        if Rrel is None:
            continue
        Rn = Rm @ Rrel
        mx, my = pix_map(Rn, Rm, x0, y0, rw, rh, F, CX, CY)
        bgs.append(remap3(nimg, mx, my)); used.append(os.path.splitext(os.path.basename(npath))[0])
        del nimg
    if not bgs:
        meta = dict(name=name, ok=False, why="no neighbour registered"); json.dump(meta, open(pp, "w")); return meta
    bg = np.nanmedian(np.stack(bgs), axis=0) if len(bgs) > 2 else np.nanmean(np.stack(bgs), axis=0)
    diff = np.nan_to_num(reg - bg, nan=0.0).astype(np.float32)
    # noise, signal mask (only where the meteor is), feathered
    lum = diff.mean(axis=2)
    sig = 1.4826 * np.median(np.abs(lum - np.median(lum)))
    sm = cv2.GaussianBlur(lum, (0, 0), 2.0)
    sm_sig = sig / (2 * np.sqrt(np.pi) * 2.0)                      # noise of a gaussian-smoothed image
    det = ((sm > 2.5 * sm_sig) & (band[y0:y1, x0:x1] > 0)).astype(np.uint8)
    n_lab, lab, stats, _ = cv2.connectedComponentsWithStats(det)
    keep = np.zeros_like(det)
    for i in range(1, n_lab):                                        # drop small blobs (residual star / noise)
        if stats[i, cv2.CC_STAT_AREA] >= 150:
            keep[lab == i] = 1
    keep = cv2.dilate(keep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    alpha = cv2.GaussianBlur(keep.astype(np.float32), (0, 0), 2.0) * (band[y0:y1, x0:x1] > 0)
    piece_cam = np.clip(diff, 0, None) * alpha[..., None]
    # onto the canvas: bbox of the region's corners
    xc0, yc0, CW, CH = canvas["canvas"]; Rref = canvas["Rref"]
    srcc = None
    if cross is not None:                                          # other camera: its vectors -> canvas camera
        srcc = dict(F=F, CX=CX, CY=CY, k1=lens["k1"], k2=lens["k2"])
        Rm = np.asarray(cross["T"]) @ Rm
    corner_v = lambda xy: mc.to_vec(np.asarray(xy, float), F, CX, CY)          # src lens is set here
    if cross is not None:
        dl = cross["lens"]
        F, CX, CY = 2 * dl["focal_px"], 2 * dl["cx"] + 0.5, 2 * dl["cy"] + 0.5
        corner_v = lambda xy, _F=srcc["F"], _X=srcc["CX"], _Y=srcc["CY"]: (
            mc.set_lens(srcc["k1"], srcc["k2"]), mc.to_vec(np.asarray(xy, float), _F, _X, _Y),
            mc.set_lens(dl["k1"], dl["k2"]))[1]
    corners = np.array([[x0, y0], [x1, y0], [x0, y1], [x1, y1], [(x0 + x1) / 2, y0], [(x0 + x1) / 2, y1],
                        [x0, (y0 + y1) / 2], [x1, (y0 + y1) / 2]], float)
    vv = (Rref.T @ Rm @ corner_v(corners).T).T
    if (vv[:, 2] <= 0.05).any():
        meta = dict(name=name, ok=False, why="behind canvas"); json.dump(meta, open(pp, "w")); return meta
    pc = mc.to_pix(vv, F, CX, CY) - [xc0, yc0]
    bx0, by0 = np.floor(pc.min(0)).astype(int) - 4; bx1, by1 = np.ceil(pc.max(0)).astype(int) + 4
    cbx0, cby0, cbx1, cby1 = max(bx0, 0), max(by0, 0), min(bx1, CW), min(by1, CH)
    if cbx0 >= cbx1 or cby0 >= cby1:
        meta = dict(name=name, ok=False, why="outside canvas"); json.dump(meta, open(pp, "w")); return meta
    mx, my = pix_map(Rm, Rref, cbx0 + xc0, cby0 + yc0, cbx1 - cbx0, cby1 - cby0, F, CX, CY, src=srcc)
    piece = remap3(piece_cam, (mx - x0).astype(np.float32), (my - y0).astype(np.float32))
    piece = np.clip(np.nan_to_num(piece, nan=0.0), 0, None)       # Lanczos ringing below 0 removed
    if piece.max() <= 0:
        meta = dict(name=name, ok=False, why="outside canvas"); json.dump(meta, open(pp, "w")); return meta
    np.save(os.path.join(out, "pieces", name + ".npy"), piece.astype(np.float32))
    # streak centre on the canvas (for numbering)
    mids = np.array([[(s[0][0] + s[1][0]) / 2, (s[0][1] + s[1][1]) / 2] for s in segs])
    vm = (Rref.T @ Rm @ corner_v(mids).T).T
    cm = (mc.to_pix(vm, F, CX, CY) - [xc0, yc0]).tolist()
    meta = dict(name=name, ok=True, bbox=[int(cbx0), int(cby0), int(cbx1), int(cby1)], neighbours=used,
                noise=float(sig), peak=float(piece.max()), flux=float(piece.sum()), centres=cm,
                partly_outside=bool(bx0 < 0 or by0 < 0 or bx1 > CW or by1 > CH), secs=round(time.time() - t0, 1))
    json.dump(meta, open(pp, "w"))
    return meta


def cmd_extract(a):
    work = a.work
    g = np.load(os.path.join(work, "geometry.npz"))
    R = dict(zip([str(x) for x in g["names"]], g["R"]))
    meteors = [str(x) for x in g["meteors"]]
    ex = json.load(open(os.path.join(work, "exif.json")))
    lens = json.load(open(a.lens))
    cvj = json.load(open(a.canvas))
    cross = None
    if a.cross:                                   # frames of another camera: canvas ref from the canvas camera
        cj = json.load(open(a.cross))
        gd = np.load(cj["dst_geometry"])
        gref = dict(zip([str(x) for x in gd["names"]], gd["R"]))[cvj["ref"]]
        cross = dict(T=np.array(cj["T"]), lens=cvj["lens"])
        if "R" in cj:                             # per-frame rotations straight into the canvas chain
            R = {k: np.array(v) for k, v in cj["R"].items()}
            meteors = [m for m in meteors if m in R]
            lens = cj.get("lens", lens)
    else:
        gref = R[cvj["ref"]]
    canvas = dict(canvas=cvj["canvas"], Rref=gref)
    files = sorted({f_ for d in a.dirs for f_ in glob.glob(os.path.join(d, "*"))
                    if f_.lower().endswith((".nef", ".arw"))}, key=os.path.basename)
    name = lambda p: os.path.splitext(os.path.basename(p))[0]
    path = {}
    for p in files:
        path.setdefault(name(p), p)
    allmet = set(meteors)
    for c in a.exclude:
        allmet |= set(re.findall(r"[A-Z]{3}_\d{4,5}", open(c, encoding="utf-8-sig").read()))
    os.makedirs(os.path.join(a.out, "pieces"), exist_ok=True)
    info = raw_info(path[meteors[0]])
    jobs = []
    for m in meteors:
        if a.only and m not in a.only:
            continue
        lay = np.load(os.path.join(work, "cache", m + "_layer.npz"))
        st = json.loads(str(lay["streaks"])) if "streaks" in lay.files else []
        if not st:
            print(f"  {m}: no streak detected, skipped"); continue
        pre, dig = re.match(r"(.*?)(\d+)$", m).groups(); num = int(dig); e = ex[m][2]
        nb = []
        for d in (-1, 1, -2, 2, -3, 3):
            nn = f"{pre}{num + d:0{len(dig)}d}"
            if nn in path and nn not in allmet and nn in ex and ex[nn][2] == e and \
                    abs((np.datetime64(ex[nn][0]) - np.datetime64(ex[m][0])) / np.timedelta64(1, "s")) < 300:
                nb.append(path[nn])
            if len(nb) == 4:
                break
        jobs.append((m, path[m], nb, st, R[m], canvas, lens, info, dict(hot=a.hot, flat=a.flat), a.out, cross))
    print(f"{len(jobs)} meteor frames")
    t0 = time.time(); res = []
    with ProcessPoolExecutor(a.workers) as ex_:
        for i, r in enumerate(ex_.map(_extract_one, jobs)):
            res.append(r)
            print(f"  {i + 1}/{len(jobs)} {r['name']}: {'ok' if r.get('ok') else r.get('why')}"
                  f"{'  (partly outside canvas)' if r.get('partly_outside') else ''}  {(time.time() - t0) / 60:.1f} min", flush=True)
    json.dump(res, open(os.path.join(a.out, "extract_summary.json"), "w"), indent=1)


def stretch(img, lo, hi, k=30):
    d = np.arcsinh(np.clip((img - lo) / (hi - lo), 0, None) * k) / np.arcsinh(k)
    return (np.nan_to_num(np.clip(d, 0, 1)) * 255).astype(np.uint8)[..., ::-1]


def recolor_measured(piece):
    """Keep the meteor's luminance detail, give every pixel the meteor's own integrated colour
    (removes the magenta fringe from the lens' chromatic focus difference)."""
    L = piece.mean(2)
    core = L > np.percentile(L[L > 0], 70) if (L > 0).any() else L > 0
    c = piece[core].sum(0); c = c / max(c.mean(), 1e-12)
    return (L[..., None] * c[None, None, :]).astype(np.float32)


def clean_piece(piece, along=5.0, width_k=2.5, feather=1.5):
    """Remove the noisy fringe around a meteor using its geometry: the streak is a straight line.
    Rotate the piece so the streak is horizontal, smooth only along the streak (keeps the cross-section
    sharp, averages the single-frame noise), keep only a band of width_k x the measured cross-section
    sigma around the line (soft edge), cut the ends where the smoothed signal drops into the noise,
    rotate back. Linear, float32."""
    L = piece.mean(2)
    if not (L > 0).any():
        return piece
    w = np.clip(L - np.percentile(L[L > 0], 50), 0, None)
    ys, xs = np.nonzero(w > 0)
    if len(xs) < 20:
        return piece
    ww = w[ys, xs]; cx, cy = np.average(xs, weights=ww), np.average(ys, weights=ww)
    C = np.cov(np.vstack([xs - cx, ys - cy]), aweights=ww)
    ev, evec = np.linalg.eigh(C); d = evec[:, 1]                       # streak direction
    ang = np.degrees(np.arctan2(d[1], d[0]))
    h, wd = L.shape
    diag = int(np.ceil(np.hypot(h, wd))) + 8
    M = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)                     # streak -> horizontal
    M[:, 2] += [diag / 2 - cx, diag / 2 - cy]
    rot = np.dstack([cv2.warpAffine(piece[..., c], M, (diag, diag), flags=cv2.INTER_LANCZOS4,
                                    borderMode=cv2.BORDER_CONSTANT, borderValue=0) for c in range(3)])
    sm = np.dstack([cv2.GaussianBlur(rot[..., c], (0, 0), sigmaX=along, sigmaY=0.01) for c in range(3)])
    Ls = sm.mean(2)
    yc = diag / 2
    rows = np.arange(diag)
    prof = Ls[:, Ls.max(0) > 0].sum(1) if (Ls.max(0) > 0).any() else Ls.sum(1)
    near = np.abs(rows - yc) < 15
    pk = prof[near] - np.median(prof[~near]) if (~near).any() else prof[near]
    yc = float(rows[near][np.argmax(pk)])                               # exact line row after rotation
    above = rows[near][pk >= 0.5 * pk.max()]
    sig = float(np.clip((above.max() - above.min() + 1) / 2.355, 0.7, 4.0))   # from the FWHM of the core
    half = width_k * sig + 0.5
    band = np.clip((half + feather - np.abs(rows - yc)) / feather, 0, 1)[:, None]
    # ends: smoothed luminance along the line vs. noise measured away from it
    line = Ls[int(yc) - 1:int(yc) + 2].mean(0)
    off = Ls[(np.abs(rows - yc) > half + 6) & (np.abs(rows - yc) < half + 20)]
    noise = 1.4826 * np.median(np.abs(off - np.median(off))) + 1e-12 if off.size else 1e-12
    on = cv2.GaussianBlur((line > 3 * noise).astype(np.float32)[None], (0, 0), sigmaX=3, sigmaY=0.01)[0]
    on = np.clip(on * 2, 0, 1)
    mask = (band * on[None, :]).astype(np.float32)
    out_rot = sm * mask[..., None]
    Mi = cv2.invertAffineTransform(M)
    out = np.dstack([cv2.warpAffine(out_rot[..., c], Mi, (wd, h), flags=cv2.INTER_LANCZOS4,
                                    borderMode=cv2.BORDER_CONSTANT, borderValue=0) for c in range(3)])
    return np.clip(out, 0, None).astype(np.float32)


def ca_equalize(layer, sigmas):
    """Blur the sharper channels so all three have the PSF width of the widest one (sigmas: R, G, B in px)."""
    s_max = max(sigmas); out = layer.copy()
    for ch, s in enumerate(sigmas):
        extra = float(np.sqrt(max(s_max ** 2 - s ** 2, 0)))
        if extra > 0.05:
            out[..., ch] = cv2.GaussianBlur(layer[..., ch], (0, 0), extra)
    return out


def cmd_compose(a):
    import tifffile
    gains = np.array(json.load(open(a.gains))["gains_rgb"], np.float32) if a.gains else np.ones(3, np.float32)
    cvj = json.load(open(a.canvas))
    xc0, yc0, CW, CH = cvj["canvas"]
    ox, oy, ow, oh = a.rect if a.rect else cvj["frame_rect"] if a.crop_frame else (0, 0, CW, CH)
    drop = set(a.drop)
    metas = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(a.out, "pieces", "*.json")))]
    metas = [m for m in metas if m.get("ok")]
    layer = np.zeros((oh, ow, 3), np.float32); used = []
    layer_fix = np.zeros((oh, ow, 3), np.float32) if a.variants else None
    for m in metas:
        if m["name"] in drop:
            continue
        bx0, by0, bx1, by1 = m["bbox"]
        ra, rb, ca, cb = max(by0, oy), min(by1, oy + oh), max(bx0, ox), min(bx1, ox + ow)
        if ra >= rb or ca >= cb:
            continue
        p = np.load(os.path.join(a.out, "pieces", m["name"] + ".npy")) * gains
        if a.clean:
            p = clean_piece(p)
        sub = p[ra - by0:rb - by0, ca - bx0:cb - bx0]
        if sub.max() <= 0:
            continue
        layer[ra - oy:rb - oy, ca - ox:cb - ox] += sub
        if layer_fix is not None:
            layer_fix[ra - oy:rb - oy, ca - ox:cb - ox] += recolor_measured(sub)
        used.append(m)
    base = os.path.join(a.out, a.name)
    tag = ("_starcal" if a.gains else "") + ("_clean" if a.clean else "")
    tifffile.imwrite(base + f"_meteors{tag}_linear_f32.tif", layer, photometric="rgb")
    if layer_fix is not None:
        tifffile.imwrite(base + f"_meteors{tag}_colorfix_linear_f32.tif", layer_fix, photometric="rgb")
        tifffile.imwrite(base + f"_meteors{tag}_caequal_linear_f32.tif", ca_equalize(layer, a.psf), photometric="rgb")
    print(f"{a.name}: {len(used)} meteor frames in view (dropped: {sorted(drop)})")
    # previews: meteors alone, numbered, and over the sky (screen-add with gain)
    sky = tifffile.imread(a.sky) if a.sky else None
    if sky is not None:
        v = sky[~np.isnan(sky[..., 1])]
        lo = np.nanpercentile(v, 5, axis=0); hi = np.nanpercentile(v, 99.8, axis=0)
    else:
        lo, hi = np.zeros(3), np.full(3, 0.05)
    s = 2000 / ow; size = (2000, int(oh * s))
    m_im = stretch(layer * a.gain + lo, lo, hi)
    num = cv2.resize(m_im, size, interpolation=cv2.INTER_AREA)
    for m in used:
        for c in m["centres"][:1]:
            x, y = (c[0] - ox) * s, (c[1] - oy) * s
            cv2.putText(num, m["name"][-4:], (int(x) + 12, int(y)), 0, 0.5, (0, 220, 255), 1, cv2.LINE_AA)
    cv2.imwrite(base + "_meteors_numbered.jpg", num, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if sky is not None:
        comp = np.where(np.isnan(sky), 0, sky) + layer * a.gain
        cv2.imwrite(base + f"_sky_plus_meteors_gain{a.gain:g}.jpg",
                    cv2.resize(stretch(comp, lo, hi), size, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 92])
    json.dump(dict(view=a.name, meteor_frames=[m["name"] for m in used], dropped=sorted(drop), gain_in_preview=a.gain),
              open(base + "_meteors_info.json", "w"), indent=1)


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    e = sp.add_parser("extract")
    e.add_argument("--work", required=True); e.add_argument("--dirs", nargs="+", required=True)
    e.add_argument("--canvas", required=True); e.add_argument("--lens", required=True)
    e.add_argument("--hot"); e.add_argument("--flat"); e.add_argument("--out", required=True)
    e.add_argument("--exclude", nargs="*", default=[]); e.add_argument("--workers", type=int, default=2)
    e.add_argument("--only", nargs="*", default=[])
    e.add_argument("--cross", help="json {T, dst_geometry}: frames are from another camera; T maps its chain "
                                   "frame into the canvas camera's chain frame (sony_to_nikon.py)")
    c = sp.add_parser("compose")
    c.add_argument("--out", required=True); c.add_argument("--canvas", required=True)
    c.add_argument("--sky"); c.add_argument("--name", required=True); c.add_argument("--crop-frame", action="store_true")
    c.add_argument("--rect", nargs=4, type=int, help="output rectangle x y w h in canvas-array pixels")
    c.add_argument("--drop", nargs="*", default=DEFAULT_DROP); c.add_argument("--gain", type=float, default=1.0)
    c.add_argument("--gains", help="star colour calibration json of the sky stack (applied to the meteors too)")
    c.add_argument("--clean", action="store_true", help="geometric clean-up of the noisy fringe (clean_piece)")
    c.add_argument("--variants", action="store_true", help="also write colour-fixed and chromatic-aberration-equalised layers")
    c.add_argument("--psf", nargs=3, type=float, default=[1.12, 0.97, 1.56], help="star PSF sigma R G B (px)")
    a = ap.parse_args()
    {"extract": cmd_extract, "compose": cmd_compose}[a.cmd](a)


if __name__ == "__main__":
    main()
